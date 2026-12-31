"""Atomic per-song partial resume checkpointing for E2E chart evaluation."""

from __future__ import annotations

import collections.abc
import dataclasses
import hashlib
import json
import os
import pathlib
import tempfile
from typing import Any

import numpy as np

from stepcovnet.e2e_eval import types

PARTIAL_RESUME_SCHEMA = "e2e_partial_resume_v1"
_NDARRAY_TAG = "__stepcovnet_ndarray__"


def partial_jsonl_path(output_path: pathlib.Path) -> pathlib.Path:
    """Return sibling ``<output>.partial.jsonl`` checkpoint path for ``output_path``.

    Args:
        output_path: Final E2E evaluation JSON output path.

    Returns:
        Path to the sibling partial JSONL checkpoint file.
    """
    return output_path.with_name(f"{output_path.name}.partial.jsonl")


def _path_size_tag(raw_path: str | None) -> str:
    """Return normalized path plus file size/mtime tag when the file exists."""
    if not raw_path:
        return ""
    path = pathlib.Path(raw_path)
    if path.is_file():
        st = path.stat()
        return f"{path.resolve(strict=False).as_posix()}@{st.st_size}:{st.st_mtime_ns}"
    return path.as_posix()


def compute_eval_config_fingerprint(
    *,
    training_index_paths: collections.abc.Sequence[str],
    preset: str | None,
    split: str,
    exclude_normalized_ids: collections.abc.Collection[str],
    exclude_bundles: collections.abc.Collection[str],
    exclude_difficulties: collections.abc.Collection[str],
    max_songs: int,
    difficulties: collections.abc.Sequence[str] | None,
    modes: collections.abc.Sequence[str],
    seeds: collections.abc.Sequence[int] | None,
    check_silence_fp: bool,
    onset_paths: collections.abc.Sequence[str],
    onset_weights: collections.abc.Sequence[float] | None,
    onset_hold_weights: collections.abc.Sequence[float] | None,
    onset_jump_weights: collections.abc.Sequence[float] | None,
    onset_intro_weights: collections.abc.Sequence[float] | None,
    onset_combiner_path: str | None,
    arrow_paths: collections.abc.Sequence[str],
    arrow_weights: collections.abc.Sequence[float] | None,
    arrow_blend_mode: str,
    arrow_meta_stacker_path: str | None,
    selection_weight_int8: bool,
    decoding: types.E2eDecodingConfig,
    onset_fingerprint: str = "",
    song_manifest: collections.abc.Sequence[tuple[str, int]] = (),
) -> str:
    """Hash preset, model paths/sizes, seeds, modes, and flags for partial resume.

    Args:
        training_index_paths: Manifest paths being evaluated.
        preset: Optional generation preset name or path.
        split: Dataset split name.
        exclude_normalized_ids: Excluded normalized song IDs.
        exclude_bundles: Excluded bundle directory names.
        exclude_difficulties: Excluded difficulty names.
        max_songs: Song cap (0 = all).
        difficulties: Optional included difficulties list.
        modes: Evaluation modes list.
        seeds: Optional explicit seeds sequence.
        check_silence_fp: Whether silence false-positive check is enabled.
        onset_paths: Resolved Stage-1 checkpoint paths.
        onset_weights: Optional Stage-1 weights.
        onset_hold_weights: Optional Stage-1 hold-head weights.
        onset_jump_weights: Optional Stage-1 jump-head weights.
        onset_intro_weights: Optional Stage-1 intro weights.
        onset_combiner_path: Optional Stage-1 combiner checkpoint path.
        arrow_paths: Resolved Stage-2 checkpoint paths.
        arrow_weights: Optional Stage-2 weights.
        arrow_blend_mode: Stage-2 ensemble blend mode.
        arrow_meta_stacker_path: Optional Stage-2 meta-stacker checkpoint path.
        selection_weight_int8: Whether INT8 weight packing is enabled.
        decoding: Full E2E decoding configuration dataclass.

    Returns:
        32-character hexadecimal SHA-256 fingerprint string.
    """
    decoding_dict = dataclasses.asdict(decoding)
    decoding_dict["selection_kind_planner_path"] = _path_size_tag(
        decoding.selection_kind_planner_path
    )
    decoding_dict["selection_kind_planner_paths"] = (
        [_path_size_tag(p) for p in decoding.selection_kind_planner_paths]
        if decoding.selection_kind_planner_paths
        else None
    )
    decoding_dict["selection_kind_planner_weights"] = (
        [float(w) for w in decoding.selection_kind_planner_weights]
        if decoding.selection_kind_planner_weights is not None
        else None
    )
    decoding_dict["selection_learned_verifier_path"] = _path_size_tag(
        decoding.selection_learned_verifier_path
    )
    payload: dict[str, Any] = {
        "schema": PARTIAL_RESUME_SCHEMA,
        "report_schema": types.SCHEMA_VERSION,
        "training_index_paths": [_path_size_tag(p) for p in training_index_paths],
        "preset": str(preset) if preset is not None else None,
        "split": str(split),
        "exclude_normalized_ids": sorted(str(x) for x in exclude_normalized_ids),
        "exclude_bundles": sorted(str(x) for x in exclude_bundles),
        "exclude_difficulties": sorted(str(x) for x in exclude_difficulties),
        "max_songs": int(max_songs),
        "difficulties": (
            [str(d) for d in difficulties] if difficulties is not None else None
        ),
        "modes": [str(m) for m in modes],
        "seeds": ([int(s) for s in seeds] if seeds else [int(decoding.seed)]),
        "check_silence_fp": bool(check_silence_fp),
        "onset_paths": [_path_size_tag(p) for p in onset_paths],
        "onset_weights": [float(w) for w in onset_weights] if onset_weights else None,
        "onset_hold_weights": (
            [float(w) for w in onset_hold_weights] if onset_hold_weights else None
        ),
        "onset_jump_weights": (
            [float(w) for w in onset_jump_weights] if onset_jump_weights else None
        ),
        "onset_intro_weights": (
            [float(w) for w in onset_intro_weights] if onset_intro_weights else None
        ),
        "onset_combiner_path": _path_size_tag(onset_combiner_path),
        "arrow_paths": [_path_size_tag(p) for p in arrow_paths],
        "arrow_weights": [float(w) for w in arrow_weights] if arrow_weights else None,
        "arrow_blend_mode": str(arrow_blend_mode),
        "arrow_meta_stacker_path": _path_size_tag(arrow_meta_stacker_path),
        "selection_weight_int8": bool(selection_weight_int8),
        "decoding": decoding_dict,
    }
    if onset_fingerprint:
        payload["onset_fingerprint"] = str(onset_fingerprint)
    if song_manifest:
        payload["song_manifest"] = sorted(
            [str(sk), int(nc)] for sk, nc in song_manifest
        )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def encode_json_value(value: Any) -> Any:
    """Recursively encode numpy arrays and scalars into lossless JSON values.

    Args:
        value: Arbitrary nested record value.

    Returns:
        JSON-serializable value preserving numpy array dtype and shape.
    """
    if isinstance(value, np.ndarray):
        return {
            _NDARRAY_TAG: True,
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "data": value.tolist(),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): encode_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_json_value(v) for v in value]
    return value


def decode_json_value(value: Any) -> Any:
    """Recursively restore values encoded by :func:`encode_json_value`.

    Args:
        value: Parsed JSON value.

    Returns:
        Restored Python/numpy structure.
    """
    if isinstance(value, dict):
        if value.get(_NDARRAY_TAG) is True:
            arr = np.asarray(value["data"], dtype=np.dtype(value["dtype"]))
            return arr.reshape(tuple(int(d) for d in value["shape"]))
        return {k: decode_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_json_value(v) for v in value]
    return value


@dataclasses.dataclass
class PartialSongEntry:
    """Persisted per-song evaluation payload for crash-safe E2E resume.

    Attributes:
        song_key: Unique song key matching ``E2eSongGroup.song_key``.
        config_fingerprint: Hash identifying the exact run configuration.
        records_by_mode: Scored chart records grouped by evaluation mode.
        counts_by_mode: Per-song ``(meter, target_density, n_pred_steps)`` tuples.
        timings: Per-song timing deltas added to global report timings.
    """

    song_key: str
    config_fingerprint: str
    records_by_mode: dict[str, list[dict[str, Any]]]
    counts_by_mode: dict[str, list[tuple[int, float, int]]]
    timings: dict[str, float]


def _entry_to_json_line(entry: PartialSongEntry) -> str:
    payload = {
        "schema": PARTIAL_RESUME_SCHEMA,
        "song_key": entry.song_key,
        "config_fingerprint": entry.config_fingerprint,
        "records_by_mode": encode_json_value(entry.records_by_mode),
        "counts_by_mode": {
            mode: [[int(m), float(td), int(np_s)] for m, td, np_s in rows]
            for mode, rows in entry.counts_by_mode.items()
        },
        "timings": {str(k): float(v) for k, v in entry.timings.items()},
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _parse_entry_line(
    raw_line: str,
    *,
    expected_fingerprint: str,
    required_modes: collections.abc.Sequence[str],
) -> PartialSongEntry | None:
    stripped = raw_line.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    if (
        obj.get("schema") != PARTIAL_RESUME_SCHEMA
        or str(obj.get("config_fingerprint", "")) != expected_fingerprint
    ):
        return None
    song_key = obj.get("song_key")
    raw_recs = obj.get("records_by_mode")
    raw_counts = obj.get("counts_by_mode")
    raw_timings = obj.get("timings")
    if (
        not isinstance(song_key, str)
        or not song_key
        or not isinstance(raw_recs, dict)
        or not isinstance(raw_counts, dict)
        or not isinstance(raw_timings, dict)
    ):
        return None
    records_by_mode: dict[str, list[dict[str, Any]]] = {}
    counts_by_mode: dict[str, list[tuple[int, float, int]]] = {}
    for mode in required_modes:
        mode_recs = raw_recs.get(mode)
        mode_cnts = raw_counts.get(mode)
        if not isinstance(mode_recs, list) or not isinstance(mode_cnts, list):
            return None
        try:
            decoded_recs = [decode_json_value(r) for r in mode_recs]
        except (ValueError, TypeError, KeyError):
            return None
        if not all(isinstance(r, dict) for r in decoded_recs):
            return None
        try:
            parsed_cnts = [
                (int(row[0]), float(row[1]), int(row[2])) for row in mode_cnts
            ]
        except (IndexError, TypeError, ValueError):
            return None
        records_by_mode[mode] = decoded_recs
        counts_by_mode[mode] = parsed_cnts
    try:
        timings = {str(k): float(v) for k, v in raw_timings.items()}
    except (TypeError, ValueError):
        return None
    return PartialSongEntry(
        song_key=song_key,
        config_fingerprint=expected_fingerprint,
        records_by_mode=records_by_mode,
        counts_by_mode=counts_by_mode,
        timings=timings,
    )


class PartialEvalStore:
    """Atomically persisted JSONL store for completed E2E song results.

    Attributes:
        path: Path to the ``<output>.partial.jsonl`` checkpoint file.
        config_fingerprint: Active run fingerprint used to isolate entries.
        modes: Required evaluation mode keys stored per song.
    """

    def __init__(
        self,
        path: pathlib.Path,
        *,
        config_fingerprint: str,
        modes: collections.abc.Sequence[str],
    ) -> None:
        self.path = pathlib.Path(path)
        self.config_fingerprint = str(config_fingerprint)
        self.modes = tuple(str(m) for m in modes)
        self._entries: dict[str, PartialSongEntry] = {}

    @property
    def entries(self) -> dict[str, PartialSongEntry]:
        """Return mapping of completed ``song_key`` to :class:`PartialSongEntry`."""
        return self._entries

    def load(self) -> int:
        """Reload valid fingerprint-matched entries from disk, ignoring bad lines.

        Returns:
            Number of valid completed song entries restored.
        """
        self._entries.clear()
        if not self.path.is_file():
            return 0
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return 0
        for line in lines:
            entry = _parse_entry_line(
                line,
                expected_fingerprint=self.config_fingerprint,
                required_modes=self.modes,
            )
            if entry is not None:
                self._entries[entry.song_key] = entry
        return len(self._entries)

    def _flush_atomic(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: pathlib.Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = pathlib.Path(tmp_file.name)
                for key in sorted(self._entries):
                    tmp_file.write(_entry_to_json_line(self._entries[key]) + "\n")
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            tmp_path.replace(self.path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def record_songs(
        self,
        new_entries: collections.abc.Sequence[PartialSongEntry],
    ) -> None:
        """Merge newly completed songs and atomically persist the JSONL checkpoint.

        Args:
            new_entries: Completed song entries from the just-finished super-batch.
        """
        if not new_entries:
            return
        for entry in new_entries:
            self._entries[entry.song_key] = entry
        self._flush_atomic()

    def clear(self) -> None:
        """Clear in-memory entries and unlink any existing partial checkpoint file."""
        self._entries.clear()
        self.path.unlink(missing_ok=True)


__all__ = [
    "PARTIAL_RESUME_SCHEMA",
    "PartialEvalStore",
    "PartialSongEntry",
    "compute_eval_config_fingerprint",
    "decode_json_value",
    "encode_json_value",
    "partial_jsonl_path",
]
