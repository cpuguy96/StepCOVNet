"""Build and load ``training_index.json`` train/val manifests (P8)."""

from __future__ import annotations

import datetime
import hashlib
import os
import pathlib
import random

from stepcovnet.dataset_prep import constants, index_io, training_loader

# Public schema, constants, and I/O helpers re-exported from index_io.
SPLIT_POLICY_STRATIFIED_SONG_V1 = index_io.SPLIT_POLICY_STRATIFIED_SONG_V1
SPLIT_TRAIN = index_io.SPLIT_TRAIN
SPLIT_VAL = index_io.SPLIT_VAL
STANDARD_INDEX_FILENAME = index_io.STANDARD_INDEX_FILENAME
STANDARD_POLICY_TAG = index_io.STANDARD_POLICY_TAG
SUBSET_POLICY_LADDER_V1 = index_io.SUBSET_POLICY_LADDER_V1
TRAINING_INDEX_FILENAME = index_io.TRAINING_INDEX_FILENAME
SplitName = index_io.SplitName
TrainingIndex = index_io.TrainingIndex
TrainingIndexCounts = index_io.TrainingIndexCounts
TrainingIndexEntry = index_io.TrainingIndexEntry
counts_from_entries = index_io.counts_from_entries
index_from_dict = index_io.index_from_dict
index_to_dict = index_io.index_to_dict
is_training_index_file = index_io.is_training_index_file
load_training_index = index_io.load_training_index
locate_training_index = index_io.locate_training_index
resolve_output_dir = index_io.resolve_output_dir
rows_from_index = index_io.rows_from_index
save_training_index = index_io.save_training_index
song_key = index_io.song_key
standard_index_path = index_io.standard_index_path
training_index_path = index_io.training_index_path
validate_training_index = index_io.validate_training_index

# Non-__all__ compatibility aliases for pre-split private names.
_counts_from_entries = counts_from_entries
_index_to_dict = index_to_dict
_index_from_dict = index_from_dict


def bundle_rng(seed: int, normalized_bundle: str) -> random.Random:
    """Return a deterministic RNG for one bundle's validation shuffle.

    Args:
        seed: Global split seed from the manifest.
        normalized_bundle: Bundle slug combined with ``seed`` for hashing.

    Returns:
        Seeded ``random.Random`` instance unique to the bundle.
    """
    digest = hashlib.sha256(f"{seed}:{normalized_bundle}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def assign_stratified_song_splits(
    songs_by_bundle: dict[str, list[str]],
    *,
    val_fraction: float,
    seed: int,
) -> dict[str, SplitName]:
    """Assign each song to train or val, stratified within bundle.

    Args:
        songs_by_bundle: ``bundle -> sorted unique song ids``.
        val_fraction: Fraction of songs per bundle assigned to validation.
        seed: Global reproducibility seed (combined per bundle for shuffling).

    Returns:
        Map ``song_key`` → ``train`` | ``val``.

    Raises:
        ValueError: When ``val_fraction`` is outside ``[0, 1)``.
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1); got {val_fraction}")

    assignments: dict[str, SplitName] = {}
    for bundle, song_ids in sorted(songs_by_bundle.items()):
        ordered = sorted(song_ids)
        n_val = int(len(ordered) * val_fraction)
        shuffled = ordered.copy()
        bundle_rng(seed, bundle).shuffle(shuffled)
        val_songs = set(shuffled[:n_val])
        for song_id in ordered:
            key = song_key(bundle, song_id)
            assignments[key] = SPLIT_VAL if song_id in val_songs else SPLIT_TRAIN
    return assignments


def relpath_under(output_dir: pathlib.Path, absolute_path: str) -> str:
    """Return ``absolute_path`` relative to resolved ``output_dir``.

    Args:
        output_dir: Preprocess output root.
        absolute_path: Absolute audio or chart path to relativize.

    Returns:
        POSIX-style path relative to ``output_dir``.
    """
    root = output_dir.resolve()
    resolved = pathlib.Path(absolute_path).resolve()
    return resolved.relative_to(root).as_posix()


def row_to_entry(
    row: training_loader.TrainingChartRow,
    split: SplitName,
    output_dir: pathlib.Path,
) -> TrainingIndexEntry:
    """Convert a discovered chart row into one manifest entry.

    Args:
        row: Training row from discovery.
        split: Assigned ``train`` or ``val`` label.
        output_dir: Preprocess output root for relative path fields.

    Returns:
        Manifest entry with audio and chart paths relative to ``output_dir``.
    """
    audio_rel = relpath_under(output_dir, row.audio_path)
    chart_rel = relpath_under(output_dir, row.chart_json_path)
    return TrainingIndexEntry(
        split=split,
        normalized_bundle=row.normalized_bundle,
        normalized_id=row.normalized_id,
        chart_index=row.chart_index,
        output_relpath=row.output_relpath,
        difficulty=row.difficulty,
        meter=row.meter,
        num_steps=row.num_steps,
        audio_relpath=audio_rel,
        chart_relpath=chart_rel,
    )


def build_training_index(
    output_dir: str | os.PathLike[str],
    *,
    val_fraction: float = 0.1,
    seed: int = 42,
    only_exported: bool = True,
    include_holdouts: bool = False,
) -> TrainingIndex:
    """Build a stratified song-level train/val manifest from prepared output.

    Args:
        output_dir: Preprocess output root (e.g. ``data/final_data``).
        val_fraction: Fraction of songs per bundle assigned to validation.
        seed: Reproducibility seed for per-bundle shuffles.
        only_exported: When True, only include exported packs from ``name_map.json``.
        include_holdouts: When True, keep songs listed in
            ``constants.PERMANENT_HOLDOUT_NORMALIZED_IDS``.

    Returns:
        In-memory manifest ready to validate and save.

    Raises:
        ValueError: When no training rows are discovered.
    """
    root = pathlib.Path(output_dir)
    rows = training_loader.discover_training_rows(
        str(root.resolve()),
        only_exported=only_exported,
        include_holdouts=include_holdouts,
    )
    if not include_holdouts:
        rows = [
            row
            for row in rows
            if row.normalized_id not in constants.PERMANENT_HOLDOUT_NORMALIZED_IDS
        ]
    if not rows:
        raise ValueError(f"No training rows found under {root}")

    songs_by_bundle: dict[str, set[str]] = {}
    for row in rows:
        songs_by_bundle.setdefault(row.normalized_bundle, set()).add(row.normalized_id)
    song_splits = assign_stratified_song_splits(
        {bundle: sorted(ids) for bundle, ids in songs_by_bundle.items()},
        val_fraction=val_fraction,
        seed=seed,
    )

    entries = [
        row_to_entry(
            row,
            song_splits[song_key(row.normalized_bundle, row.normalized_id)],
            root,
        )
        for row in rows
    ]
    entries.sort(
        key=lambda entry: (
            entry.split,
            entry.normalized_bundle,
            entry.normalized_id,
            entry.chart_index,
        )
    )
    index = TrainingIndex(
        schema_version=constants.SCHEMA_VERSION,
        output_dir=str(root.resolve()),
        split_policy=SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=seed,
        val_fraction=val_fraction,
        created_at=datetime.datetime.now(tz=datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        counts=counts_from_entries(entries),
        entries=entries,
    )
    errors = validate_training_index(index)
    if errors:
        raise ValueError("training index validation failed: " + "; ".join(errors))
    return index


def file_sha256(path: str | os.PathLike[str]) -> str:
    """Return the hex SHA-256 digest of a file.

    Args:
        path: File to digest.

    Returns:
        Lowercase hex digest.
    """
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def entry_sort_key(entry: TrainingIndexEntry) -> tuple[str, str, str, int]:
    """Return the canonical ordering key for a manifest row.

    Args:
        entry: Row to order.

    Returns:
        Split, bundle, song id, and chart index.
    """
    return (
        entry.split,
        entry.normalized_bundle,
        entry.normalized_id,
        entry.chart_index,
    )


def nested_sample(
    pool: list[TrainingIndexEntry],
    count: int,
    *,
    seed: int,
    label: str,
) -> list[TrainingIndexEntry]:
    """Return ``count`` rows drawn in a size-independent, nesting order.

    The pool is sorted, then shuffled once by a generator seeded only from
    ``seed`` and ``label``. Taking a prefix means a larger ``count`` is a
    superset of a smaller one, and a draw for one split cannot be perturbed by
    the size of another split's draw.

    Args:
        pool: Candidate rows for one split.
        count: Number of rows to take.
        seed: Sampling seed shared by the whole manifest.
        label: Split name mixed into the generator seed.

    Returns:
        Selected rows, in shuffled order.
    """
    shuffled = sorted(pool, key=_entry_sort_key)
    random.Random(f"{seed}:{label}").shuffle(shuffled)
    return shuffled[:count]


def build_training_index_subset(
    source_path: str | os.PathLike[str],
    *,
    train_rows: int,
    val_rows: int,
    seed: int = 42,
    policy_tag: str = SUBSET_POLICY_LADDER_V1,
) -> TrainingIndex:
    """Sample fixed train/val row counts from an existing P8 manifest.

    Draws are independent per split and nest as counts grow, so a subset built
    with a larger ``train_rows`` keeps the same val rows and contains the
    smaller subset's train rows. Protocol: ``docs/research/archive/AR_SCALING_LADDER.md``.

    Args:
        source_path: Path to a full ``training_index.json``.
        train_rows: Number of train chart rows to keep.
        val_rows: Number of val chart rows to keep.
        seed: Shuffle seed for reproducible sampling.
        policy_tag: Suffix recorded in ``split_policy`` for traceability.

    Returns:
        New manifest sharing ``output_dir`` with the source index.

    Raises:
        ValueError: When requested counts exceed available rows or validation fails.
    """
    if train_rows < 1 or val_rows < 1:
        raise ValueError("train_rows and val_rows must be at least 1")
    source = load_training_index(source_path)
    train_pool = [entry for entry in source.entries if entry.split == SPLIT_TRAIN]
    val_pool = [entry for entry in source.entries if entry.split == SPLIT_VAL]
    if train_rows > len(train_pool):
        raise ValueError(
            f"train_rows={train_rows} exceeds available train rows ({len(train_pool)})",
        )
    if val_rows > len(val_pool):
        raise ValueError(
            f"val_rows={val_rows} exceeds available val rows ({len(val_pool)})",
        )
    sampled = nested_sample(
        train_pool,
        train_rows,
        seed=seed,
        label=SPLIT_TRAIN,
    ) + nested_sample(val_pool, val_rows, seed=seed, label=SPLIT_VAL)
    sampled.sort(key=_entry_sort_key)
    subset = TrainingIndex(
        schema_version=source.schema_version,
        output_dir=source.output_dir,
        split_policy=f"{source.split_policy}+{policy_tag}",
        split_seed=seed,
        val_fraction=val_rows / (train_rows + val_rows),
        created_at=datetime.datetime.now(tz=datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ",
        ),
        counts=counts_from_entries(sampled),
        entries=sampled,
        source_sha256=file_sha256(source_path),
    )
    errors = validate_training_index(subset)
    if errors:
        raise ValueError(
            f"invalid training index subset from {source_path}: " + "; ".join(errors),
        )
    return subset


def filter_training_index(
    source_path: str | os.PathLike[str],
    *,
    keep_difficulties: frozenset[str] | set[str] | None = None,
    policy_tag: str = STANDARD_POLICY_TAG,
) -> TrainingIndex:
    """Keep chart rows whose difficulty is in ``keep_difficulties``.

    Song-level train/val assignments are unchanged. Default keeps the five
    StepMania standard labels (drops ``edit`` and other custom charts) so Dataset
    A matches the DDC 450-chart table (`donahue2017ddc`).

    Args:
        source_path: Path to an existing ``training_index.json``.
        keep_difficulties: Lowercase labels to keep. Defaults to
            ``dataset_prep.constants.STANDARD_DIFFICULTIES``.
        policy_tag: Suffix appended to ``split_policy`` for traceability.

    Returns:
        New manifest sharing ``output_dir`` with the source index.

    Raises:
        ValueError: When ``policy_tag`` is empty, no rows remain, or validation
            fails.
    """
    tag = str(policy_tag).strip()
    if not tag:
        raise ValueError("policy_tag must be a non-empty string")
    allowed = {
        item.lower()
        for item in (
            keep_difficulties
            if keep_difficulties is not None
            else constants.STANDARD_DIFFICULTIES
        )
    }
    if not allowed:
        raise ValueError("keep_difficulties must contain at least one label")
    source = load_training_index(source_path)
    kept = [entry for entry in source.entries if entry.difficulty.lower() in allowed]
    if not kept:
        raise ValueError(
            f"no chart rows left after filtering difficulties {sorted(allowed)}"
        )
    kept.sort(key=_entry_sort_key)
    filtered = TrainingIndex(
        schema_version=source.schema_version,
        output_dir=source.output_dir,
        split_policy=f"{source.split_policy}+{tag}",
        split_seed=source.split_seed,
        val_fraction=source.val_fraction,
        created_at=datetime.datetime.now(tz=datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ",
        ),
        counts=counts_from_entries(kept),
        entries=kept,
        source_sha256=file_sha256(source_path),
    )
    errors = validate_training_index(filtered)
    if errors:
        raise ValueError(
            f"invalid filtered training index from {source_path}: " + "; ".join(errors),
        )
    return filtered


def unique_audio_relpaths(entries: list[TrainingIndexEntry]) -> set[str]:
    """Return the set of ``audio_relpath`` values referenced by manifest rows.

    Args:
        entries: Manifest rows.

    Returns:
        Unique audio paths relative to the preprocess output root.
    """
    return {entry.audio_relpath for entry in entries}


def manifest_split_enabled(
    train_dir: str | os.PathLike[str],
    val_dir: str | os.PathLike[str],
) -> bool:
    """Return True when train and val share one root that has ``training_index.json``.

    Args:
        train_dir: Training data directory or manifest path.
        val_dir: Validation data directory or manifest path.

    Returns:
        True when both references resolve to the same indexed output root.
    """
    train_ref = pathlib.Path(train_dir)
    val_ref = pathlib.Path(val_dir)
    if is_training_index_file(train_ref) and is_training_index_file(val_ref):
        return train_ref.resolve() == val_ref.resolve()
    train_root = train_ref.resolve()
    val_root = val_ref.resolve()
    if train_root != val_root:
        return False
    return training_index_path(train_root).is_file()


def rows_for_split(
    data_ref: str | os.PathLike[str],
    split: SplitName,
) -> list[training_loader.TrainingChartRow]:
    """Load chart rows for one split from a manifest file or output root.

    Args:
        data_ref: ``training_index.json`` path or preprocess output directory.
        split: ``train`` or ``val`` split to materialize.

    Returns:
        Sorted chart rows for the requested split.
    """
    index_path, data_root = locate_training_index(data_ref)
    if index_path is None:
        index_path = training_index_path(data_root)
    index = load_training_index(index_path)
    root = resolve_output_dir(index, index_path)
    return rows_from_index(index, root, split=split)


_bundle_rng = bundle_rng
_relpath_under = relpath_under
_row_to_entry = row_to_entry
_entry_sort_key = entry_sort_key
_nested_sample = nested_sample

__all__ = [
    "SPLIT_POLICY_STRATIFIED_SONG_V1",
    "SPLIT_TRAIN",
    "SPLIT_VAL",
    "STANDARD_INDEX_FILENAME",
    "STANDARD_POLICY_TAG",
    "SUBSET_POLICY_LADDER_V1",
    "TRAINING_INDEX_FILENAME",
    "SplitName",
    "TrainingIndex",
    "TrainingIndexCounts",
    "TrainingIndexEntry",
    "assign_stratified_song_splits",
    "build_training_index",
    "build_training_index_subset",
    "bundle_rng",
    "counts_from_entries",
    "entry_sort_key",
    "file_sha256",
    "filter_training_index",
    "index_from_dict",
    "index_to_dict",
    "is_training_index_file",
    "load_training_index",
    "locate_training_index",
    "manifest_split_enabled",
    "nested_sample",
    "relpath_under",
    "resolve_output_dir",
    "row_to_entry",
    "rows_for_split",
    "rows_from_index",
    "save_training_index",
    "song_key",
    "standard_index_path",
    "training_index_path",
    "unique_audio_relpaths",
    "validate_training_index",
]
