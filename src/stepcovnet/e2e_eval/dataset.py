"""Ground-truth manifest loader for end-to-end StepMania evaluation."""

from __future__ import annotations

import collections
import collections.abc
import json
import pathlib
from typing import Any

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.e2e_eval import types
from stepcovnet.slot48 import slots as ddcl_slots


def load_e2e_song_groups(
    training_index_paths: collections.abc.Sequence[str | pathlib.Path],
    *,
    split: training_index.SplitName = training_index.SPLIT_VAL,
    exclude_normalized_ids: collections.abc.Collection[str] | None = None,
    exclude_bundles: collections.abc.Collection[str] | None = None,
    exclude_difficulties: collections.abc.Collection[str] | None = None,
    max_songs: int = 0,
    difficulties: collections.abc.Collection[str] | None = None,
) -> list[types.E2eSongGroup]:
    """Load and deduplicate ground-truth songs and charts across manifests.

    Args:
        training_index_paths: One or more ``training_index*.json`` paths.
        split: Manifest split to load (``"train"`` or ``"val"``).
        exclude_normalized_ids: Optional collection of normalized song IDs to omit.
        exclude_bundles: Optional collection of lowercase bundle names to omit.
        exclude_difficulties: Optional collection of lowercase difficulty names to omit.
        max_songs: Optional positive limit on sorted songs to load (``0`` = all).
        difficulties: Optional collection of lowercase difficulty names to keep.

    Returns:
        Sorted list of :class:`E2eSongGroup` instances.

    Raises:
        ValueError: If ``training_index_paths`` is empty.
    """
    if not training_index_paths:
        raise ValueError("training_index_paths must contain at least one manifest path")

    excluded = {
        str(x).strip() for x in (exclude_normalized_ids or ()) if str(x).strip()
    }
    excluded_bundles = {
        str(b).strip().lower() for b in (exclude_bundles or ()) if str(b).strip()
    }
    excluded_diffs = {
        str(d).strip().lower() for d in (exclude_difficulties or ()) if str(d).strip()
    }
    diff_filter = (
        {str(d).strip().lower() for d in difficulties if str(d).strip()}
        if difficulties
        else None
    )

    by_song: dict[str, list[Any]] = collections.defaultdict(list)
    seen_song_rows: set[tuple[str, int, str]] = set()
    for raw_idx_path in training_index_paths:
        idx_path = pathlib.Path(raw_idx_path)
        idx = training_index.load_training_index(idx_path)
        root = training_index.resolve_output_dir(idx, idx_path)
        rows = training_index.rows_from_index(idx, root, split=split)
        for row in rows:
            if excluded and row.normalized_id in excluded:
                continue
            audio_p = pathlib.Path(row.audio_path)
            bundle_name = audio_p.parent.parent.name.lower()
            if excluded_bundles and bundle_name in excluded_bundles:
                continue
            song_key = f"{audio_p.parent.parent.name}/{audio_p.parent.name}"
            dedup_key = (song_key, int(row.chart_index), str(row.chart_json_path))
            if dedup_key in seen_song_rows:
                continue
            seen_song_rows.add(dedup_key)
            by_song[song_key].append(row)

    groups: list[types.E2eSongGroup] = []
    for song_key in sorted(by_song):
        song_rows = by_song[song_key]
        audio_path = str(song_rows[0].audio_path)
        norm_id = str(song_rows[0].normalized_id)
        chart_path = pathlib.Path(song_rows[0].chart_json_path)
        doc = prep_models.ParsedSongPack.from_dict(
            json.loads(chart_path.read_text(encoding="utf-8"))
        )
        song_timing = prep_models.resolve_timing_segments(doc.metadata)
        offset_sec = float(doc.metadata.offset_sec)
        if not song_timing or any(float(seg.bpm) <= 0.0 for seg in song_timing):
            continue
        gt_bpm = float(doc.metadata.initial_bpm)
        if gt_bpm <= 0.0:
            gt_bpm = float(np.median([float(seg.bpm) for seg in song_timing]))

        max_time = 0.0
        seen_charts: set[tuple[str, int]] = set()
        raw_charts: list[
            tuple[
                str,
                int,
                np.ndarray,
                np.ndarray,
                tuple[prep_models.TimingSegment, ...],
            ]
        ] = []
        for row in song_rows:
            chart = doc.charts[int(row.chart_index)]
            diff_label = str(chart.summary.difficulty).strip().lower()
            if excluded_diffs and diff_label in excluded_diffs:
                continue
            if diff_filter is not None and diff_label not in diff_filter:
                continue
            meter = int(chart.summary.meter)
            if (diff_label, meter) in seen_charts:
                continue
            seen_charts.add((diff_label, meter))

            times = np.asarray(chart.times_sec, dtype=np.float64).reshape(-1)
            codes = np.asarray(chart.column_codes, dtype=np.int64).reshape(-1)
            if times.size == 0 or times.size != codes.size:
                continue
            keep = codes != 0
            times = times[keep]
            codes = codes[keep]
            if times.size == 0:
                continue
            order = np.argsort(times, kind="stable")
            times = times[order]
            codes = codes[order]
            max_time = max(max_time, float(times[-1]))
            raw_charts.append(
                (diff_label, meter, times, codes, tuple(chart.timing_segments))
            )

        if not raw_charts:
            continue

        last_beat = ddcl_slots.time_to_beat(max_time, offset_sec, song_timing)
        n_gt_beats = max(2, int(np.ceil(last_beat)) + 1)
        beat_edges = ddcl_slots.beat_times_sec(n_gt_beats, offset_sec, song_timing)
        gt_beats_grid = beat_edges[:-1]
        if gt_beats_grid.size < 2 or not np.all(np.diff(gt_beats_grid) > 0.0):
            continue
        oracle_grid = beat_tracking.BeatGrid(
            beat_times=gt_beats_grid,
            downbeat_times=gt_beats_grid[::4],
            bpm=gt_bpm,
            tracker="oracle",
        )

        chart_objs: list[types.E2eChartGroundTruth] = []
        for diff_label, meter, times, codes, chart_timing in raw_charts:
            if chart_timing:
                c_beats = ddcl_slots.times_to_beats_array(
                    times, offset_sec, chart_timing
                )
                c_n_beats = max(2, int(np.ceil(float(c_beats[-1]))) + 1)
            else:
                c_beats = oracle_grid.times_to_beats(times)
                c_n_beats = n_gt_beats
            chart_objs.append(
                types.E2eChartGroundTruth(
                    song_key=song_key,
                    normalized_id=norm_id,
                    difficulty=diff_label,
                    meter=meter,
                    gt_times_sec=times,
                    gt_arrow_codes=codes,
                    n_gt_beats=c_n_beats,
                    target_density=float(times.size) / float(c_n_beats),
                    gt_beats=c_beats,
                )
            )
        chart_objs.sort(key=lambda c: (c.meter, c.target_density, c.difficulty))
        groups.append(
            types.E2eSongGroup(
                song_key=song_key,
                normalized_id=norm_id,
                audio_path=audio_path,
                oracle_grid=oracle_grid,
                gt_bpm=gt_bpm,
                charts=tuple(chart_objs),
            )
        )
        if max_songs > 0 and len(groups) >= max_songs:
            break

    return groups


__all__ = ["load_e2e_song_groups"]
