"""Training index schema, JSON serialization, and manifest path/row I/O."""

from __future__ import annotations

import dataclasses
import os
import pathlib
from typing import Literal

from stepcovnet.core import serde as _serde
from stepcovnet.dataset_prep import constants, training_loader

SplitName = Literal["train", "val"]

SPLIT_TRAIN: SplitName = "train"
SPLIT_VAL: SplitName = "val"
SPLIT_POLICY_STRATIFIED_SONG_V1 = "stratified_song_v1"
SUBSET_POLICY_LADDER_V1 = "ladder_v1"
STANDARD_POLICY_TAG = "standard_v1"
TRAINING_INDEX_FILENAME = "training_index.json"
STANDARD_INDEX_FILENAME = "training_index_standard.json"


@dataclasses.dataclass
class TrainingIndexEntry:
    """One row in ``training_index.json`` — a single chart block with split label.

    Attributes:
        split: ``train`` or ``val``.
        normalized_bundle: Output bundle slug.
        normalized_id: Output song slug within the bundle.
        chart_index: Index into ``charts[]`` inside the JSON file.
        output_relpath: ``{bundle}/{id}`` relative to the preprocess output root.
        difficulty: Lowercase difficulty label for this chart block.
        meter: Raw ``#METER`` for this chart block.
        num_steps: Encoded step count for this chart block.
        audio_relpath: Audio path relative to ``output_dir``.
        chart_relpath: ``.chart.json`` path relative to ``output_dir``.
    """

    split: SplitName
    normalized_bundle: str
    normalized_id: str
    chart_index: int
    output_relpath: str
    difficulty: str
    meter: int
    num_steps: int
    audio_relpath: str
    chart_relpath: str


@dataclasses.dataclass
class TrainingIndexCounts:
    """Aggregate song and chart-row counts per split.

    Attributes:
        songs: Song counts keyed by ``train`` or ``val``.
        rows: Chart-row counts keyed by ``train`` or ``val``.
    """

    songs: dict[SplitName, int]
    rows: dict[SplitName, int]


@dataclasses.dataclass
class TrainingIndex:
    """Flat training manifest for ``final_data`` with train/val assignment.

    Attributes:
        schema_version: Manifest layout version.
        output_dir: Preprocess output root used to build the manifest.
        split_policy: Split algorithm identifier (``stratified_song_v1``).
        split_seed: Reproducibility seed for per-bundle shuffles.
        val_fraction: Fraction of songs per bundle assigned to validation.
        created_at: ISO-8601 UTC timestamp when the manifest was built.
        counts: Aggregate song and row counts per split.
        entries: One row per chart block with split label and relative paths.
        source_sha256: Hex digest of the manifest a subset was sampled from;
            empty for manifests built directly from a preprocess output root.
    """

    schema_version: int
    output_dir: str
    split_policy: str
    split_seed: int
    val_fraction: float
    created_at: str
    counts: TrainingIndexCounts
    entries: list[TrainingIndexEntry]
    source_sha256: str = ""


def training_index_path(output_dir: str | os.PathLike[str]) -> pathlib.Path:
    """Return ``training_index.json`` path under ``output_dir``.

    Args:
        output_dir: Preprocess output root.

    Returns:
        Path to ``{output_dir}/training_index.json``.
    """
    return pathlib.Path(output_dir) / TRAINING_INDEX_FILENAME


def is_training_index_file(path: str | os.PathLike[str]) -> bool:
    """Return True when ``path`` points at a training manifest JSON file.

    Args:
        path: Candidate manifest file or directory reference.

    Returns:
        True for an existing ``training_index.json`` or ``.json`` manifest file.
    """
    target = pathlib.Path(path)
    return target.is_file() and (
        target.name == TRAINING_INDEX_FILENAME or target.suffix.lower() == ".json"
    )


def resolve_output_dir(
    index: TrainingIndex,
    index_path: str | os.PathLike[str],
) -> pathlib.Path:
    """Resolve the prepared data root for a loaded manifest.

    Prefers ``index.output_dir`` when that directory exists. Otherwise falls back
    to the directory containing ``index_path`` when it looks like a prep output root.

    Args:
        index: Loaded training manifest.
        index_path: Path used to load ``index`` (for sibling-root fallback).

    Returns:
        Absolute preprocess output root for chart and audio paths.

    Raises:
        ValueError: When neither stored nor sibling output roots exist.
    """
    stored = pathlib.Path(index.output_dir)
    if stored.is_dir():
        return stored.resolve()

    sibling_root = pathlib.Path(index_path).resolve().parent
    if (sibling_root / "name_map.json").is_file() or any(
        sibling_root.rglob("*.chart.json")
    ):
        return sibling_root

    raise ValueError(
        f"cannot resolve data root for training index {index_path}: "
        f"output_dir {index.output_dir!r} is missing"
    )


def locate_training_index(
    data_ref: str | os.PathLike[str],
) -> tuple[pathlib.Path | None, pathlib.Path]:
    """Interpret ``data_ref`` as a manifest file path or prepared output root.

    Args:
        data_ref: ``training_index.json`` path or preprocess output directory.

    Returns:
        ``(index_path, data_root)`` when a manifest is found; otherwise
        ``(None, data_ref)`` resolved as a directory path.
    """
    ref = pathlib.Path(data_ref)
    if is_training_index_file(ref):
        index = load_training_index(ref)
        return ref.resolve(), resolve_output_dir(index, ref)

    if ref.is_dir():
        candidate = training_index_path(ref)
        if candidate.is_file():
            index = load_training_index(candidate)
            return candidate.resolve(), resolve_output_dir(index, candidate)

    return None, ref.resolve()


def rows_from_index(
    index: TrainingIndex,
    output_dir: pathlib.Path,
    split: SplitName | None = None,
    *,
    include_holdouts: bool = False,
) -> list[training_loader.TrainingChartRow]:
    """Materialize chart rows from a loaded manifest.

    Args:
        index: Loaded training manifest.
        output_dir: Preprocess output root for resolving relative paths.
        split: When set, keep only rows assigned to this split.
        include_holdouts: When True, keep songs listed in
            ``constants.PERMANENT_HOLDOUT_NORMALIZED_IDS``.

    Returns:
        Sorted chart rows with absolute audio and chart JSON paths.
    """
    root = output_dir.resolve()
    rows: list[training_loader.TrainingChartRow] = []
    for entry in index.entries:
        if split is not None and entry.split != split:
            continue
        if (
            not include_holdouts
            and entry.normalized_id in constants.PERMANENT_HOLDOUT_NORMALIZED_IDS
        ):
            continue
        audio_path = (root / entry.audio_relpath).resolve()
        chart_path = (root / entry.chart_relpath).resolve()
        rows.append(
            training_loader.TrainingChartRow(
                normalized_bundle=entry.normalized_bundle,
                normalized_id=entry.normalized_id,
                chart_index=entry.chart_index,
                output_relpath=entry.output_relpath,
                chart_json_path=str(chart_path),
                audio_path=str(audio_path),
                difficulty=entry.difficulty,
                meter=entry.meter,
                num_steps=entry.num_steps,
            )
        )
    rows.sort(
        key=lambda row: (row.normalized_bundle, row.normalized_id, row.chart_index)
    )
    return rows


def song_key(normalized_bundle: str, normalized_id: str) -> str:
    """Return stable song identifier for split assignment.

    Args:
        normalized_bundle: Output bundle slug.
        normalized_id: Output song slug within the bundle.

    Returns:
        ``{normalized_bundle}/{normalized_id}`` string.
    """
    return f"{normalized_bundle}/{normalized_id}"


def counts_from_entries(
    entries: list[TrainingIndexEntry],
) -> TrainingIndexCounts:
    """Aggregate per-split song and row counts from manifest entries.

    Args:
        entries: Flat manifest rows with split labels.

    Returns:
        Song and row totals keyed by ``train`` and ``val``.
    """
    songs: dict[SplitName, set[str]] = {SPLIT_TRAIN: set(), SPLIT_VAL: set()}
    rows: dict[SplitName, int] = {SPLIT_TRAIN: 0, SPLIT_VAL: 0}
    for entry in entries:
        rows[entry.split] += 1
        songs[entry.split].add(song_key(entry.normalized_bundle, entry.normalized_id))
    return TrainingIndexCounts(
        songs={SPLIT_TRAIN: len(songs[SPLIT_TRAIN]), SPLIT_VAL: len(songs[SPLIT_VAL])},
        rows=rows,
    )


def index_to_dict(index: TrainingIndex) -> dict:
    """Serialize a training manifest to a JSON-compatible mapping.

    Args:
        index: In-memory manifest.

    Returns:
        Dictionary suitable for ``json.dump``.
    """
    payload = {
        "schema_version": index.schema_version,
        "output_dir": index.output_dir,
        "split_policy": index.split_policy,
        "split_seed": index.split_seed,
        "val_fraction": index.val_fraction,
        "created_at": index.created_at,
        "counts": {
            "songs": dict(index.counts.songs),
            "rows": dict(index.counts.rows),
        },
        "entries": [dataclasses.asdict(entry) for entry in index.entries],
    }
    if index.source_sha256:
        payload["source_sha256"] = index.source_sha256
    return payload


def index_from_dict(data: dict) -> TrainingIndex:
    """Parse a training manifest from a JSON-compatible mapping.

    Args:
        data: Root object loaded from ``training_index.json``.

    Returns:
        In-memory manifest without post-load validation.

    Raises:
        ValueError: When ``schema_version`` is missing or unsupported.
    """
    version = data.get("schema_version")
    if version is None:
        raise ValueError("missing schema_version in training_index.json")
    if version != constants.SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {version}; expected {constants.SCHEMA_VERSION}"
        )
    counts_raw = data.get("counts") or {}
    songs_raw = counts_raw.get("songs") or {}
    rows_raw = counts_raw.get("rows") or {}
    counts = TrainingIndexCounts(
        songs={
            SPLIT_TRAIN: int(songs_raw.get(SPLIT_TRAIN, 0)),
            SPLIT_VAL: int(songs_raw.get(SPLIT_VAL, 0)),
        },
        rows={
            SPLIT_TRAIN: int(rows_raw.get(SPLIT_TRAIN, 0)),
            SPLIT_VAL: int(rows_raw.get(SPLIT_VAL, 0)),
        },
    )
    entries = [TrainingIndexEntry(**item) for item in data.get("entries") or []]
    return TrainingIndex(
        schema_version=version,
        output_dir=str(data.get("output_dir", "")),
        split_policy=str(data.get("split_policy", "")),
        split_seed=int(data.get("split_seed", 0)),
        val_fraction=float(data.get("val_fraction", 0.0)),
        created_at=str(data.get("created_at", "")),
        counts=counts,
        entries=entries,
        source_sha256=str(data.get("source_sha256", "")),
    )


def save_training_index(
    index: TrainingIndex,
    path: str | os.PathLike[str] | None = None,
) -> pathlib.Path:
    """Write manifest JSON to ``path`` or ``{output_dir}/training_index.json``.

    Args:
        index: Manifest to serialize.
        path: Optional explicit output path; defaults to ``index.output_dir``.

    Returns:
        Path where the manifest was written.
    """
    target = (
        pathlib.Path(path)
        if path is not None
        else training_index_path(index.output_dir)
    )
    return _serde.save_json(target, index_to_dict(index))


def load_training_index(
    path: str | os.PathLike[str],
    *,
    include_holdouts: bool = False,
) -> TrainingIndex:
    """Load and parse ``training_index.json``.

    Permanent holdouts (``constants.PERMANENT_HOLDOUT_NORMALIZED_IDS``) are
    stripped from both splits and recomputed counts unless
    ``include_holdouts=True``.

    Args:
        path: Path to a training manifest JSON file.
        include_holdouts: When True, keep permanent holdout songs if present.

    Returns:
        Validated in-memory manifest.

    Raises:
        ValueError: When schema version is unsupported or validation fails.
    """
    target = pathlib.Path(path)
    data = _serde.load_versioned_json(
        target, constants.SCHEMA_VERSION, label="training_index.json"
    )
    index = index_from_dict(data)
    errors = validate_training_index(index)
    if errors:
        raise ValueError(f"invalid training index {target}: " + "; ".join(errors))
    if not include_holdouts:
        filtered = [
            entry
            for entry in index.entries
            if entry.normalized_id not in constants.PERMANENT_HOLDOUT_NORMALIZED_IDS
        ]
        if len(filtered) != len(index.entries):
            index = dataclasses.replace(
                index,
                entries=filtered,
                counts=counts_from_entries(filtered),
            )
    return index


def validate_training_index(index: TrainingIndex) -> list[str]:
    """Return human-readable validation errors; empty when valid.

    Args:
        index: Manifest to validate in memory.

    Returns:
        Validation error messages; empty list when ``index`` is valid.
    """
    errors: list[str] = []
    if index.schema_version != constants.SCHEMA_VERSION:
        errors.append(
            f"unsupported schema_version {index.schema_version}; "
            f"expected {constants.SCHEMA_VERSION}"
        )
    if index.split_policy != SPLIT_POLICY_STRATIFIED_SONG_V1 and not (
        index.split_policy.startswith(f"{SPLIT_POLICY_STRATIFIED_SONG_V1}+")
    ):
        errors.append(f"unsupported split_policy {index.split_policy!r}")

    song_splits: dict[str, set[SplitName]] = {}
    train_audio: set[str] = set()
    val_audio: set[str] = set()

    for entry in index.entries:
        key = song_key(entry.normalized_bundle, entry.normalized_id)
        song_splits.setdefault(key, set()).add(entry.split)
        if entry.split == SPLIT_TRAIN:
            train_audio.add(entry.audio_relpath)
        else:
            val_audio.add(entry.audio_relpath)

    for key, splits in sorted(song_splits.items()):
        if len(splits) != 1:
            errors.append(f"song {key} has mixed splits: {sorted(splits)}")

    overlap = train_audio & val_audio
    if overlap:
        errors.append(f"audio paths in both splits: {sorted(overlap)[:3]}")

    if not index.entries:
        errors.append("entries is empty")

    return errors


def standard_index_path(output_dir: str | os.PathLike[str]) -> pathlib.Path:
    """Return ``{output_dir}/training_index_standard.json``.

    Args:
        output_dir: Preprocess output root that holds the full manifest.

    Returns:
        Path to the standard-difficulty (no ``edit``) training manifest.
    """
    return pathlib.Path(output_dir) / STANDARD_INDEX_FILENAME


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
    "counts_from_entries",
    "index_from_dict",
    "index_to_dict",
    "is_training_index_file",
    "load_training_index",
    "locate_training_index",
    "resolve_output_dir",
    "rows_from_index",
    "save_training_index",
    "song_key",
    "standard_index_path",
    "training_index_path",
    "validate_training_index",
]
