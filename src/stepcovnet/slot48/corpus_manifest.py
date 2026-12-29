"""Unified multi-root clean corpus manifest builder."""

from __future__ import annotations

import collections
import dataclasses
import datetime
import json
import pathlib
from collections.abc import Mapping, Sequence

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import feature_extract, models, training_index
from stepcovnet.slot48 import corpus_quota, pack_audit_keys, pack_ergonomics

# Public quota types and helpers re-exported from corpus_quota.
BPM_BUCKET_TARGETS = corpus_quota.BPM_BUCKET_TARGETS
CANONICAL_FEATURE_SUFFIXES = corpus_quota.CANONICAL_FEATURE_SUFFIXES
GENRE_BUCKET_TARGETS = corpus_quota.GENRE_BUCKET_TARGETS
QuotaDashboard = corpus_quota.QuotaDashboard
UnifiedSongRecord = corpus_quota.UnifiedSongRecord
compute_capped_song_weights = corpus_quota.compute_capped_song_weights
compute_quota_dashboard = corpus_quota.compute_quota_dashboard
format_quota_dashboard = corpus_quota.format_quota_dashboard

__all__ = [
    "BPM_BUCKET_TARGETS",
    "CANONICAL_FEATURE_SUFFIXES",
    "GENRE_BUCKET_TARGETS",
    "UNIFIED_MANIFEST_SCHEMA_VERSION",
    "CorpusSourceSpec",
    "QuotaDashboard",
    "UnifiedSongRecord",
    "build_unified_manifest",
    "compute_capped_song_weights",
    "compute_quota_dashboard",
    "format_quota_dashboard",
    "parse_source_specs",
]

UNIFIED_MANIFEST_SCHEMA_VERSION: int = 1


@dataclasses.dataclass(frozen=True)
class CorpusSourceSpec:
    """Reference to one prepared corpus root and its manifest path.

    Attributes:
        label: Short human-readable corpus label (e.g. ``"pad_expansion"``).
        index_path: Path to ``training_index*.json``.
        data_root: Prepared corpus root directory (defaults to ``index_path.parent``).
    """

    label: str
    index_path: pathlib.Path
    data_root: pathlib.Path


def parse_source_specs(raw_specs: Sequence[str]) -> list[CorpusSourceSpec]:
    """Parse ``label=index_path`` CLI arguments into ``CorpusSourceSpec`` objects.

    Args:
        raw_specs: Sequence of ``"label=path/to/training_index.json"`` strings
            (or bare paths whose parent directory name becomes the label).

    Returns:
        Ordered list of resolved ``CorpusSourceSpec`` instances.

    Raises:
        ValueError: When a spec string is empty or malformed.
    """
    specs: list[CorpusSourceSpec] = []
    for raw in raw_specs:
        token = str(raw or "").strip()
        if not token:
            raise ValueError("Source specification must not be empty")
        if "=" in token:
            label, path_str = token.split("=", 1)
            label = label.strip()
            path_str = path_str.strip()
            if not label or not path_str:
                raise ValueError(f"Malformed source spec: {token!r}")
            idx_path = pathlib.Path(path_str)
        else:
            idx_path = pathlib.Path(token)
            label = idx_path.parent.name or idx_path.stem
        specs.append(
            CorpusSourceSpec(
                label=label,
                index_path=idx_path,
                data_root=idx_path.parent,
            )
        )
    return specs


def _check_missing_canonical_features(
    audio_dir: pathlib.Path,
    feature_stem: str,
) -> tuple[str, ...]:
    """Return missing canonical feature sidecar suffixes beside ``audio_dir``."""
    return tuple(
        suffix
        for suffix in corpus_quota.CANONICAL_FEATURE_SUFFIXES
        if not (audio_dir / f"{feature_stem}{suffix}").is_file()
    )


def build_unified_manifest(
    sources: Sequence[CorpusSourceSpec],
    *,
    exclude_bundles: Sequence[str] = (),
    exclude_normalized_ids: Sequence[str] = (),
    protected_roots: Sequence[str | pathlib.Path] = (),
    strict_protected_roots: bool = True,
    pack_genre_map: Mapping[str, str] | None = None,
    max_pack_share: float = 0.05,
    max_charter_share: float = 0.08,
    balance_genres: bool = False,
    target_songs: int = 4000,
    check_features: bool = False,
) -> tuple[dict[str, object], corpus_quota.QuotaDashboard]:
    """Merge multi-root manifests into one deduplicated, weight-capped manifest.

    Enforces zero-leakage protection (by ``normalized_id``, title/artist key,
    AND full-file audio SHA-256) against ``protected_roots`` across all splits,
    prioritizes ``val`` before ``train`` during cross-source deduplication so
    validation songs never leak into training, and evaluates diversity strictly
    over each song's included manifest charts.

    Args:
        sources: Ordered list of prepared corpus sources to merge.
        exclude_bundles: Bundle slugs excluded from the unified corpus.
        exclude_normalized_ids: Extra song slugs excluded alongside permanent
            holdouts.
        protected_roots: Protected OOD/holdout roots excluded from all splits.
        strict_protected_roots: When True, fail loud if any protected root is
            missing or unreadable.
        pack_genre_map: Optional mapping ``normalized_bundle -> genre_bucket``.
        max_pack_share: Maximum weighted share for any single pack in ``train``.
        max_charter_share: Maximum weighted share for any known charter in ``train``.
        balance_genres: When True, softly rebalance mapped genre buckets toward
            ``GENRE_BUCKET_TARGETS`` before enforcing pack/charter caps.
        target_songs: Target training song count reported in the dashboard.
        check_features: When True, inspect disk for all 8 canonical sidecar files.

    Returns:
        Tuple ``(manifest_payload, quota_dashboard)``.

    Raises:
        ValueError: When ``pack_genre_map`` contains unknown genre bucket names.
    """
    excl_bundles = {str(b).strip().lower() for b in exclude_bundles if str(b).strip()}
    excl_ids = {
        str(s).strip().lower()
        for s in (
            *prep_constants.PERMANENT_HOLDOUT_NORMALIZED_IDS,
            *exclude_normalized_ids,
        )
        if str(s).strip()
    }
    prot_ids, prot_titles, prot_hashes = pack_audit_keys.collect_protected_song_keys(
        protected_roots, strict=strict_protected_roots
    )
    valid_buckets = set(corpus_quota.GENRE_BUCKET_TARGETS)
    genre_map: dict[str, str] = {}
    for k, v in (pack_genre_map or {}).items():
        bucket = str(v).strip()
        if bucket not in valid_buckets:
            raise ValueError(
                f"Unknown genre bucket {bucket!r} for pack {k!r}; "
                f"expected one of {sorted(valid_buckets)}"
            )
        genre_map[str(k).strip().lower()] = bucket

    # Gather candidate song groups across all sources; process ``val`` before
    # ``train`` so a song present in any val split never leaks into train.
    candidates: list[
        tuple[
            int,
            int,
            CorpusSourceSpec,
            pathlib.Path,
            str,
            str,
            str,
            list[training_index.TrainingIndexEntry],
        ]
    ] = []
    for src_order, spec in enumerate(sources):
        idx_obj = training_index.load_training_index(spec.index_path)
        out_root = training_index.resolve_output_dir(idx_obj, spec.index_path)
        by_song: dict[tuple[str, str, str], list[training_index.TrainingIndexEntry]] = (
            collections.defaultdict(list)
        )
        for entry in idx_obj.entries:
            bundle = entry.normalized_bundle
            nid = entry.normalized_id
            if bundle.lower() in excl_bundles or nid.lower() in excl_ids:
                continue
            if (
                str(entry.difficulty).strip().lower()
                not in pack_ergonomics.STANDARD_DIFFICULTIES
            ):
                continue
            by_song[(entry.split, bundle, nid)].append(entry)
        for (split, bundle, nid), entries in sorted(by_song.items()):
            split_rank = 0 if split == training_index.SPLIT_VAL else 1
            candidates.append(
                (split_rank, src_order, spec, out_root, split, bundle, nid, entries)
            )
    candidates.sort(key=lambda item: (item[0], item[1], item[5], item[6]))

    seen_song_ids: set[str] = set()
    seen_title_keys: set[str] = set()
    seen_audio_hashes: set[str] = set()
    skipped_missing_files = 0
    raw_songs: list[
        tuple[
            CorpusSourceSpec,
            str,
            str,
            str,
            str,
            str,
            pack_ergonomics.SongDiversityMetrics,
            tuple[str, ...],
            list[training_index.TrainingIndexEntry],
        ]
    ] = []

    for _, _, spec, out_root, split, bundle, nid, entries in candidates:
        chart_path = (
            out_root / pathlib.Path(entries[0].chart_relpath)
            if entries[0].chart_relpath
            else models.chart_json_path(out_root, bundle, nid)
        )
        audio_path = out_root / pathlib.Path(entries[0].audio_relpath)
        if not chart_path.is_file() or not audio_path.is_file():
            skipped_missing_files += 1
            continue
        try:
            pack = feature_extract.load_parsed_chart_json(chart_path)
        except (OSError, ValueError, json.JSONDecodeError):
            skipped_missing_files += 1
            continue
        title = pack.metadata.title
        artist = pack.metadata.artist
        t_slug, at_slug = pack_audit_keys.normalize_title_key(title, artist)
        a_slug = at_slug.split("::", 1)[0]
        nid_l = nid.lower()
        audio_sha = pack_audit_keys.compute_file_sha256(audio_path)

        if (
            nid_l in prot_ids
            or pack_audit_keys.matches_title_keys(title, artist, prot_titles)
            or audio_sha in prot_hashes
        ):
            continue
        is_dup = (
            nid_l in seen_song_ids
            or audio_sha in seen_audio_hashes
            or pack_audit_keys.matches_title_keys(title, artist, seen_title_keys)
        )
        if is_dup:
            continue

        included_indices = [int(e.chart_index) for e in entries]
        _, _, div = pack_ergonomics.evaluate_pad_legality(
            pack, included_chart_indices=included_indices
        )
        feat_stem = pathlib.Path(entries[0].audio_relpath).stem or nid
        missing = (
            _check_missing_canonical_features(audio_path.parent, feat_stem)
            if check_features
            else ()
        )
        seen_song_ids.add(nid_l)
        seen_audio_hashes.add(audio_sha)
        if t_slug and a_slug:
            seen_title_keys.add(at_slug)
        if len(t_slug) >= 4:
            seen_title_keys.add(t_slug)
        raw_songs.append(
            (spec, split, bundle, nid, title, artist, div, missing, entries)
        )

    train_indices = [
        i for i, item in enumerate(raw_songs) if item[1] == training_index.SPLIT_TRAIN
    ]
    train_packs = [raw_songs[i][2] for i in train_indices]
    train_charters = [raw_songs[i][6].charter for i in train_indices]
    train_genres = [
        genre_map.get(raw_songs[i][2].lower(), "unassigned") for i in train_indices
    ]
    train_weights = corpus_quota.compute_capped_song_weights(
        train_packs,
        train_charters,
        max_pack_share=max_pack_share,
        max_charter_share=max_charter_share,
        genre_buckets=train_genres if balance_genres else None,
        target_genre_shares=(
            corpus_quota.GENRE_BUCKET_TARGETS if balance_genres else None
        ),
    )
    weight_by_idx = dict(zip(train_indices, train_weights, strict=True))

    records: list[corpus_quota.UnifiedSongRecord] = []
    manifest_entries: list[dict[str, object]] = []
    for idx, (
        spec,
        split,
        bundle,
        nid,
        title,
        artist,
        div,
        missing,
        entries,
    ) in enumerate(raw_songs):
        weight = round(float(weight_by_idx.get(idx, 1.0)), 6)
        diffs = tuple(sorted({str(e.difficulty).strip().lower() for e in entries}))
        rec = corpus_quota.UnifiedSongRecord(
            source_label=spec.label,
            data_root=spec.data_root.as_posix(),
            split=split,
            bundle=bundle,
            song_id=nid,
            title=title,
            artist=artist,
            charter=div.charter,
            genre_bucket=genre_map.get(bundle.lower(), "unassigned"),
            n_charts=len(entries),
            difficulties=diffs,
            total_steps=sum(int(e.num_steps) for e in entries),
            sample_weight=weight,
            initial_bpm=div.initial_bpm,
            bpm_bucket=div.bpm_bucket,
            first_note_beat=div.first_note_beat,
            is_immediate_intro=div.is_immediate_intro,
            mean_hold_start_rate=div.mean_hold_start_rate,
            hold_style_bucket=div.hold_style_bucket,
            mean_jump_rate=div.mean_jump_rate,
            has_triplets=div.has_triplets,
            has_32nds=div.has_32nds,
            missing_features=missing,
        )
        records.append(rec)
        for entry in entries:
            manifest_entries.append(
                {
                    "source_label": spec.label,
                    "data_root": spec.data_root.as_posix(),
                    "split": entry.split,
                    "normalized_bundle": entry.normalized_bundle,
                    "normalized_id": entry.normalized_id,
                    "chart_index": entry.chart_index,
                    "output_relpath": entry.output_relpath,
                    "difficulty": entry.difficulty,
                    "meter": entry.meter,
                    "num_steps": entry.num_steps,
                    "audio_relpath": entry.audio_relpath,
                    "chart_relpath": entry.chart_relpath,
                    "sample_weight": weight,
                    "genre_bucket": rec.genre_bucket,
                    "charter": rec.charter,
                }
            )

    dashboard = corpus_quota.compute_quota_dashboard(
        records, target_songs=target_songs, checked_features=check_features
    )
    payload: dict[str, object] = {
        "schema_version": UNIFIED_MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.datetime.now(tz=datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "policy": {
            "max_pack_share": float(max_pack_share),
            "max_charter_share": float(max_charter_share),
            "balance_genres": bool(balance_genres),
            "target_songs": int(target_songs),
        },
        "sources": [
            {
                "label": s.label,
                "index_path": s.index_path.as_posix(),
                "data_root": s.data_root.as_posix(),
            }
            for s in sources
        ],
        "counts": {
            "train_songs": dashboard.train_songs,
            "val_songs": dashboard.val_songs,
            "train_charts": dashboard.train_charts,
            "train_steps": dashboard.train_steps,
            "total_entries": len(manifest_entries),
            "n_packs": dashboard.n_packs,
            "n_known_charters": dashboard.n_known_charters,
            "skipped_missing_files": skipped_missing_files,
        },
        "songs": [dataclasses.asdict(r) for r in records],
        "entries": manifest_entries,
    }
    return payload, dashboard
