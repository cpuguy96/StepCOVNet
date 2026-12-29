"""Song-level sampling-weight capping and live corpus quota dashboard."""

from __future__ import annotations

import collections
import dataclasses
import math
import warnings
from collections.abc import Mapping, Sequence

from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import pack_ergonomics

__all__ = [
    "BPM_BUCKET_TARGETS",
    "CANONICAL_FEATURE_SUFFIXES",
    "GENRE_BUCKET_TARGETS",
    "QuotaDashboard",
    "UnifiedSongRecord",
    "compute_capped_song_weights",
    "compute_quota_dashboard",
    "format_quota_dashboard",
]

CANONICAL_FEATURE_SUFFIXES: tuple[str, ...] = (
    ".omar_rq.npy",
    ".muq.npy",
    ".mert_l2_6_10_16.npy",
    ".spectral48_44k.npy",
    ".stems48_44k.npy",
    ".accomp_hpss48.npy",
    ".chroma.npy",
    ".beat_this_act.npy",
)

GENRE_BUCKET_TARGETS: dict[str, float] = {
    "electronic_itg": 0.35,
    "pop_vocaloid_anime": 0.20,
    "rock_metal_punk": 0.15,
    "hiphop_rnb_funk": 0.10,
    "acoustic_piano_vgm": 0.10,
    "world_chiptune_edge": 0.10,
}

BPM_BUCKET_TARGETS: dict[str, float] = {
    "lt_105": 0.15,
    "105_145": 0.45,
    "145_185": 0.30,
    "ge_185": 0.10,
}


@dataclasses.dataclass(frozen=True)
class UnifiedSongRecord:
    """Song-level unified manifest record with caps, weights, and telemetry.

    Attributes:
        source_label: Source corpus label.
        data_root: Relative or POSIX corpus root path string.
        split: Dataset split (``"train"`` or ``"val"``).
        bundle: Normalized pack bundle slug.
        song_id: Normalized song slug.
        title: Song display title.
        artist: Song artist string.
        charter: Canonical charter credit slug (``"unknown"`` if blank).
        genre_bucket: Assigned genre bucket slug (``"unassigned"`` if unmapped).
        n_charts: Number of included non-edit charts for this song.
        difficulties: Sorted difficulty labels present for this song.
        total_steps: Total step rows across included charts.
        sample_weight: Song sampling weight (mean ``1.0`` across ``train`` songs).
        initial_bpm: Primary song tempo in BPM.
        bpm_bucket: Canonical BPM bucket slug.
        first_note_beat: Earliest step beat across included charts.
        is_immediate_intro: True when ``first_note_beat < 8.0``.
        mean_hold_start_rate: Press-weighted hold-start rate.
        hold_style_bucket: Canonical hold-density bucket slug.
        mean_jump_rate: Press-weighted jump rate.
        has_triplets: True when real ``12th/24th`` triplets appear.
        has_32nds: True when real ``32nd``-note bursts appear on challenge/hardest.
        missing_features: Missing canonical feature sidecar suffixes.
    """

    source_label: str
    data_root: str
    split: str
    bundle: str
    song_id: str
    title: str
    artist: str
    charter: str
    genre_bucket: str
    n_charts: int
    difficulties: tuple[str, ...]
    total_steps: int
    sample_weight: float
    initial_bpm: float
    bpm_bucket: str
    first_note_beat: float | None
    is_immediate_intro: bool
    mean_hold_start_rate: float
    hold_style_bucket: str
    mean_jump_rate: float
    has_triplets: bool
    has_32nds: bool
    missing_features: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class QuotaDashboard:
    """Live corpus quota and diversity coverage snapshot for train songs.

    Attributes:
        target_songs: Target training song count for quota gap calculations.
        train_songs: Included unique training songs.
        val_songs: Included unique validation songs.
        train_charts: Included training chart rows.
        train_steps: Included training step count.
        n_packs: Unique pack bundles in training split.
        n_known_charters: Unique non-unknown charter slugs in training split.
        full_5diff_share: Fraction of train songs with all 5 standard diffs.
        multi_diff_ge3_share: Fraction of train songs with ``>= 3`` standard diffs.
        single_diff_share: Fraction of train songs with exactly 1 standard diff.
        immediate_intro_share: Fraction of train songs starting at ``beat < 8``.
        triplet_song_share: Fraction of train songs with active ``12th/24th`` notes.
        subdiv32_song_share: Fraction of train songs with active ``32nd`` flourishes.
        mean_jump_rate: Unweighted mean jump rate across train songs.
        difficulty_counts: Train chart counts per difficulty label.
        bpm_bucket_counts: Train song counts per BPM bucket.
        hold_style_counts: Train song counts per hold-density bucket.
        genre_bucket_counts: Train song counts per assigned genre bucket.
        top_packs_raw: Top 5 packs as ``(bundle, count, raw_share, weighted_share)``.
        top_charters_raw: Top 5 known charters as
            ``(charter, count, raw_share, weighted_share)``.
        max_pack_weighted_share: Maximum pack weight share after capping.
        max_charter_weighted_share: Maximum known-charter weight share after capping.
        missing_feature_counts: Count of train songs missing each canonical suffix.
        checked_features: True when feature sidecar parity was audited on disk.
    """

    target_songs: int
    train_songs: int
    val_songs: int
    train_charts: int
    train_steps: int
    n_packs: int
    n_known_charters: int
    full_5diff_share: float
    multi_diff_ge3_share: float
    single_diff_share: float
    immediate_intro_share: float
    triplet_song_share: float
    subdiv32_song_share: float
    mean_jump_rate: float
    difficulty_counts: dict[str, int]
    bpm_bucket_counts: dict[str, int]
    hold_style_counts: dict[str, int]
    genre_bucket_counts: dict[str, int]
    top_packs_raw: tuple[tuple[str, int, float, float], ...]
    top_charters_raw: tuple[tuple[str, int, float, float], ...]
    max_pack_weighted_share: float
    max_charter_weighted_share: float
    missing_feature_counts: dict[str, int]
    checked_features: bool


def _project_group_cap_exact(
    weights: list[float],
    groups: Sequence[str | None],
    cap: float,
) -> tuple[list[float], bool]:
    """Apply exact locked water-filling so no non-None group exceeds ``cap``.

    Repeatedly locks groups above ``cap`` at exactly ``cap`` and redistributes
    freed mass strictly to unlocked items, guaranteeing exact single-constraint
    convergence in at most ``len(unique_groups)`` steps.

    Args:
        weights: Positive probability weights summing to ``1.0``.
        groups: Per-item group key (``None`` items are uncapped).
        cap: Maximum allowed total weight per non-None group.

    Returns:
        Tuple ``(projected_weights, changed)``.
    """
    out = list(weights)
    indices_by_group: dict[str, list[int]] = collections.defaultdict(list)
    for idx, grp in enumerate(groups):
        if grp is not None:
            indices_by_group[grp].append(idx)
    locked_groups: set[str] = set()
    changed = False

    while True:
        totals = {
            grp: sum(out[idx] for idx in idxs)
            for grp, idxs in indices_by_group.items()
            if grp not in locked_groups
        }
        newly_over = [grp for grp, tot in totals.items() if tot > cap + 1e-12]
        if not newly_over:
            return out, changed

        changed = True
        for grp in newly_over:
            locked_groups.add(grp)
            scale = cap / totals[grp]
            for idx in indices_by_group[grp]:
                out[idx] *= scale

        locked_mass = float(len(locked_groups)) * cap
        remaining_mass = max(1.0 - locked_mass, 0.0)
        free_indices = [
            idx
            for idx, grp in enumerate(groups)
            if grp is None or grp not in locked_groups
        ]
        free_mass = sum(out[idx] for idx in free_indices)
        free_scale = remaining_mass / max(free_mass, 1e-15)
        for idx in free_indices:
            out[idx] *= free_scale
        tot_all = sum(out)
        out = [w / tot_all for w in out]


def compute_capped_song_weights(
    packs: Sequence[str],
    charters: Sequence[str],
    *,
    max_pack_share: float = 0.05,
    max_charter_share: float = 0.08,
    genre_buckets: Sequence[str] | None = None,
    target_genre_shares: Mapping[str, float] | None = None,
    max_weight_ratio: float = 8.0,
    max_iters: int = 64,
    strict_caps: bool = False,
) -> list[float]:
    """Compute mean-1.0 song sampling weights enforcing pack and charter caps.

    Alternates exact locked water-filling projections on known-charter caps and
    pack caps (ending on pack caps) so every feasible constraint converges
    tightly. When fewer packs or charters exist than ``1 / cap``, effective
    caps relax automatically to the minimum feasible uniform floor
    (``1 / n_packs`` and ``max(0, 1 - unknown_pack_budget) / n_known_charters``).
    When pack and charter caps remain jointly infeasible, warns or raises
    under ``strict_caps=True`` instead of silently returning violated shares.

    Args:
        packs: Per-song pack bundle slugs.
        charters: Per-song normalized charter slugs (``"unknown"`` uncapped).
        max_pack_share: Maximum total probability mass for any single pack.
        max_charter_share: Maximum total probability mass for any known charter.
        genre_buckets: Optional per-song genre bucket slugs for gentle balancing.
        target_genre_shares: Optional finite positive target share map.
        max_weight_ratio: Soft upper bound on ``max(w) / min(w)`` during genre
            balancing before hard pack/charter capping.
        max_iters: Maximum alternating projection iterations (``>= 1``).
        strict_caps: When True, raise ``ValueError`` if pack and charter caps
            do not jointly converge within tolerance.

    Returns:
        List of positive float sampling weights with mean ``1.0``.

    Raises:
        ValueError: When input lengths mismatch, bounds are invalid/non-finite,
            or ``strict_caps=True`` and constraints are jointly infeasible.
    """
    n = len(packs)
    if len(charters) != n:
        raise ValueError("packs and charters must have the same length")
    if genre_buckets is not None and len(genre_buckets) != n:
        raise ValueError("genre_buckets must match length of packs")
    p_cap = float(max_pack_share)
    if not (math.isfinite(p_cap) and 0.0 < p_cap <= 1.0):
        raise ValueError(f"max_pack_share must be in (0, 1]; got {max_pack_share}")
    c_cap = float(max_charter_share)
    if not (math.isfinite(c_cap) and 0.0 < c_cap <= 1.0):
        raise ValueError(
            f"max_charter_share must be in (0, 1]; got {max_charter_share}"
        )
    w_ratio = float(max_weight_ratio)
    if not (math.isfinite(w_ratio) and w_ratio >= 1.0):
        raise ValueError(f"max_weight_ratio must be >= 1.0; got {max_weight_ratio}")
    if int(max_iters) < 1:
        raise ValueError(f"max_iters must be >= 1; got {max_iters}")
    if target_genre_shares is not None and any(
        not (math.isfinite(float(v)) and float(v) > 0.0)
        for v in target_genre_shares.values()
    ):
        raise ValueError(
            "target_genre_shares values must all be finite and strictly positive"
        )
    if n == 0:
        return []

    weights = [1.0 / float(n)] * n
    eff_pack_cap = max(p_cap, 1.0 / float(len(set(packs))))
    charter_groups: list[str | None] = [None if c == "unknown" else c for c in charters]
    known_charters = {c for c in charter_groups if c is not None}
    # Bound unknown-charter absorption by the pack cap of packs containing
    # unknown-charter songs so a single unknown pack cannot inflate over cap.
    packs_with_unknown = {
        p for p, c in zip(packs, charter_groups, strict=True) if c is None
    }
    unknown_pack_budget = min(1.0, float(len(packs_with_unknown)) * eff_pack_cap)
    eff_charter_cap = (
        max(c_cap, max(0.0, 1.0 - unknown_pack_budget) / float(len(known_charters)))
        if known_charters
        else c_cap
    )

    if genre_buckets is not None and target_genre_shares:
        bucket_indices: dict[str, list[int]] = collections.defaultdict(list)
        for idx, bucket in enumerate(genre_buckets):
            if bucket in target_genre_shares:
                bucket_indices[bucket].append(idx)
        if bucket_indices:
            max_target = max(float(target_genre_shares[b]) for b in bucket_indices)
            target_sum = sum(
                float(target_genre_shares[b]) / max_target for b in bucket_indices
            )
            mapped_mass = sum(len(idxs) for idxs in bucket_indices.values()) / float(n)
            for bucket, idxs in bucket_indices.items():
                rel_share = (
                    float(target_genre_shares[bucket]) / max_target
                ) / target_sum
                desired = mapped_mass * rel_share
                per_song = max(desired / float(len(idxs)), 1e-15)
                for idx in idxs:
                    weights[idx] = per_song
            max_allowed = min(weights) * w_ratio
            weights = [min(w, max_allowed) for w in weights]
            tot = sum(weights)
            weights = [w / tot for w in weights]

    for _ in range(int(max_iters)):
        charter_changed = False
        if known_charters:
            weights, charter_changed = _project_group_cap_exact(
                weights, charter_groups, eff_charter_cap
            )
        weights, pack_changed = _project_group_cap_exact(weights, packs, eff_pack_cap)
        if not pack_changed and not charter_changed:
            break

    pack_totals: dict[str, float] = collections.defaultdict(float)
    charter_totals: dict[str, float] = collections.defaultdict(float)
    for p, c, w in zip(packs, charter_groups, weights, strict=True):
        pack_totals[p] += w
        if c is not None:
            charter_totals[c] += w
    max_p = max(pack_totals.values(), default=0.0)
    max_c = max(charter_totals.values(), default=0.0)
    if max_p > eff_pack_cap + 1e-5 or max_c > eff_charter_cap + 1e-5:
        msg = (
            "Pack/charter cap constraints did not jointly converge "
            f"(max_pack={max_p:.4f} vs cap={eff_pack_cap:.4f}, "
            f"max_charter={max_c:.4f} vs cap={eff_charter_cap:.4f})"
        )
        if strict_caps:
            raise ValueError(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

    return [float(w * n) for w in weights]


def compute_quota_dashboard(
    records: Sequence[UnifiedSongRecord],
    *,
    target_songs: int = 4000,
    checked_features: bool = False,
) -> QuotaDashboard:
    """Aggregate live corpus quota and diversity metrics across song records.

    Args:
        records: Unified song records (train + val).
        target_songs: Target training song count for progress tracking.
        checked_features: Whether canonical feature sidecar existence was checked.

    Returns:
        Populated ``QuotaDashboard`` summary.
    """
    train_recs = [r for r in records if r.split == training_index.SPLIT_TRAIN]
    val_recs = [r for r in records if r.split == training_index.SPLIT_VAL]
    n_train = len(train_recs)
    denom = float(max(n_train, 1))
    total_weight = sum(r.sample_weight for r in train_recs) or 1.0
    std_diff_set = set(pack_ergonomics.STANDARD_DIFFICULTIES)

    diff_counts: dict[str, int] = dict.fromkeys(
        pack_ergonomics.STANDARD_DIFFICULTIES, 0
    )
    bpm_counts: dict[str, int] = dict.fromkeys(pack_ergonomics.BPM_BUCKET_ORDER, 0)
    hold_counts: dict[str, int] = dict.fromkeys(pack_ergonomics.HOLD_STYLE_ORDER, 0)
    genre_counts: dict[str, int] = collections.defaultdict(int)
    pack_counts: dict[str, int] = collections.defaultdict(int)
    pack_weights: dict[str, float] = collections.defaultdict(float)
    charter_counts: dict[str, int] = collections.defaultdict(int)
    charter_weights: dict[str, float] = collections.defaultdict(float)
    missing_feat_counts: dict[str, int] = dict.fromkeys(CANONICAL_FEATURE_SUFFIXES, 0)

    n_full5 = 0
    n_ge3 = 0
    for rec in train_recs:
        std_present = {d for d in rec.difficulties if d in std_diff_set}
        for diff in std_present:
            diff_counts[diff] += 1
        if len(std_present) == len(std_diff_set):
            n_full5 += 1
        if len(std_present) >= 3:
            n_ge3 += 1
        bpm_counts[rec.bpm_bucket] = bpm_counts.get(rec.bpm_bucket, 0) + 1
        hold_counts[rec.hold_style_bucket] = (
            hold_counts.get(rec.hold_style_bucket, 0) + 1
        )
        genre_counts[rec.genre_bucket] += 1
        pack_counts[rec.bundle] += 1
        pack_weights[rec.bundle] += rec.sample_weight / total_weight
        if rec.charter != "unknown":
            charter_counts[rec.charter] += 1
            charter_weights[rec.charter] += rec.sample_weight / total_weight
        for suf in rec.missing_features:
            missing_feat_counts[suf] = missing_feat_counts.get(suf, 0) + 1

    top_packs = tuple(
        (b, c, c / denom, pack_weights[b])
        for b, c in sorted(pack_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    )
    top_charters = tuple(
        (ch, c, c / denom, charter_weights[ch])
        for ch, c in sorted(charter_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    )

    return QuotaDashboard(
        target_songs=int(target_songs),
        train_songs=n_train,
        val_songs=len(val_recs),
        train_charts=sum(r.n_charts for r in train_recs),
        train_steps=sum(r.total_steps for r in train_recs),
        n_packs=len(pack_counts),
        n_known_charters=len(charter_counts),
        full_5diff_share=(n_full5 / denom) if n_train else 0.0,
        multi_diff_ge3_share=(n_ge3 / denom) if n_train else 0.0,
        single_diff_share=(
            sum(1 for r in train_recs if r.n_charts == 1) / denom if n_train else 0.0
        ),
        immediate_intro_share=(
            sum(1 for r in train_recs if r.is_immediate_intro) / denom
            if n_train
            else 0.0
        ),
        triplet_song_share=(
            sum(1 for r in train_recs if r.has_triplets) / denom if n_train else 0.0
        ),
        subdiv32_song_share=(
            sum(1 for r in train_recs if r.has_32nds) / denom if n_train else 0.0
        ),
        mean_jump_rate=(
            sum(r.mean_jump_rate for r in train_recs) / denom if n_train else 0.0
        ),
        difficulty_counts=diff_counts,
        bpm_bucket_counts=bpm_counts,
        hold_style_counts=hold_counts,
        genre_bucket_counts=dict(sorted(genre_counts.items())),
        top_packs_raw=top_packs,
        top_charters_raw=top_charters,
        max_pack_weighted_share=max(pack_weights.values(), default=0.0),
        max_charter_weighted_share=max(charter_weights.values(), default=0.0),
        missing_feature_counts=missing_feat_counts if checked_features else {},
        checked_features=checked_features,
    )


def format_quota_dashboard(dashboard: QuotaDashboard) -> str:
    """Format a compact human-readable corpus quota & diversity dashboard.

    Args:
        dashboard: Computed ``QuotaDashboard`` instance.

    Returns:
        Multi-line summary string suitable for terminal logs.
    """
    n = max(dashboard.train_songs, 1)
    pct_target = 100.0 * dashboard.train_songs / float(max(dashboard.target_songs, 1))
    lines = [
        "=== Unified Corpus Quota Dashboard ===",
        (
            f"Train: {dashboard.train_songs:,} / {dashboard.target_songs:,} target songs "
            f"({pct_target:.1f}%) | {dashboard.train_charts:,} charts | "
            f"{dashboard.train_steps:,} steps | {dashboard.n_packs} packs | "
            f"{dashboard.n_known_charters} charters | Val: {dashboard.val_songs:,} songs"
        ),
        (
            f"Spread: multi>=3={100.0 * dashboard.multi_diff_ge3_share:.1f}% (target >=80%) | "
            f"full-5diff={100.0 * dashboard.full_5diff_share:.1f}% | "
            f"single-diff={100.0 * dashboard.single_diff_share:.1f}% (cap <=15%) | "
            f"intro<8b={100.0 * dashboard.immediate_intro_share:.1f}% (target >=40%)"
        ),
        (
            f"Rhythm/Style: triplets={100.0 * dashboard.triplet_song_share:.1f}% (>=15%) | "
            f"32nds={100.0 * dashboard.subdiv32_song_share:.1f}% (>=10%) | "
            f"mean_jump={100.0 * dashboard.mean_jump_rate:.2f}% | "
            f"holds={dashboard.hold_style_counts}"
        ),
        (
            "BPM buckets: "
            + ", ".join(
                f"{b}={dashboard.bpm_bucket_counts.get(b, 0)} "
                f"({100.0 * dashboard.bpm_bucket_counts.get(b, 0) / n:.1f}% vs "
                f"{100.0 * BPM_BUCKET_TARGETS[b]:.0f}%)"
                for b in pack_ergonomics.BPM_BUCKET_ORDER
            )
        ),
        (
            f"Concentration (weighted max): "
            f"pack={100.0 * dashboard.max_pack_weighted_share:.2f}%, "
            f"charter={100.0 * dashboard.max_charter_weighted_share:.2f}%"
        ),
    ]
    if dashboard.genre_bucket_counts:
        g_parts: list[str] = []
        for bucket, count in dashboard.genre_bucket_counts.items():
            tgt = GENRE_BUCKET_TARGETS.get(bucket)
            if tgt is not None:
                g_parts.append(
                    f"{bucket}={count}({100.0 * count / n:.1f}% vs {100.0 * tgt:.0f}%)"
                )
            else:
                g_parts.append(f"{bucket}={count}({100.0 * count / n:.1f}%)")
        lines.append("Genre buckets: " + ", ".join(g_parts))
    if dashboard.top_packs_raw:
        top_s = ", ".join(
            f"{b}:{c}({100.0 * rs:.1f}%->w{100.0 * ws:.1f}%)"
            for b, c, rs, ws in dashboard.top_packs_raw[:3]
        )
        lines.append(f"Top packs (raw->weighted): {top_s}")
    if dashboard.top_charters_raw:
        top_c = ", ".join(
            f"{ch}:{c}({100.0 * rs:.1f}%->w{100.0 * ws:.1f}%)"
            for ch, c, rs, ws in dashboard.top_charters_raw[:3]
        )
        lines.append(f"Top charters (raw->weighted): {top_c}")
    if dashboard.checked_features:
        gaps = {k: v for k, v in dashboard.missing_feature_counts.items() if v > 0}
        lines.append(
            "Canonical 8-feature parity: "
            + ("100% complete" if not gaps else f"missing={gaps}")
        )
    if dashboard.target_songs > 0 and dashboard.train_songs < dashboard.target_songs:
        deficit = dashboard.target_songs - dashboard.train_songs
        est_raw = math.ceil(deficit / 0.60)
        lines.append(
            f"[QUOTA SHORTFALL] Train is {deficit:,} songs short of target "
            f"({dashboard.train_songs:,} / {dashboard.target_songs:,}; "
            f"~{est_raw:,}+ raw songs needed at ~60% post-audit/val yield)."
        )
    return "\n".join(lines)
