"""Shared synthetic dataset and chart fixtures for ``tests/selection``."""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import constants, datasets


def _arrow_code(row: str) -> int:
    return int(row, 4)


_SMALL_MERT_DIM = 16
_SMALL_DDCL_MERT_HIDDEN = 16


def _write_synthetic_selection_dataset(
    root: pathlib.Path,
    *,
    with_mel: bool = True,
    with_mert: bool = False,
    mert_dim: int = constants.MERT_DIM,
) -> pathlib.Path:
    """Create a tiny 2-song (1 train, 1 val) manifest + chart JSON + audio caches."""
    entries: list[training_index.TrainingIndexEntry] = []
    patterns = [
        ("1000", "0100", "0010", "0001", "2000", "0100", "3000", "1001"),
        ("0001", "0010", "0100", "1000", "0020", "1000", "0030", "0110"),
    ]
    for song_idx, (song_id, split) in enumerate(
        (("song_train", "train"), ("song_val", "val"))
    ):
        song_dir = root / "pack" / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        audio_path = song_dir / f"{song_id}.ogg"
        audio_path.write_bytes(b"")

        rows = list(patterns[song_idx] * 3)  # 24 steps
        times = [0.5 * (i + 1) for i in range(len(rows))]
        codes = [_arrow_code(r) for r in rows]

        chart = prep_models.ParsedChart(
            summary=prep_models.ChartSummary(
                stepstype="dance-single",
                difficulty="hard",
                difficulty_kind="standard",
                meter=8,
                chart_name="",
                credit="",
                num_steps=len(rows),
            ),
            times_sec=times,
            arrow_rows=rows,
            column_codes=codes,
        )
        pack = prep_models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle="pack",
            normalized_id=song_id,
            source_pack_relpath=f"pack/{song_id}",
            source_simfile=f"{song_id}.sm",
            metadata=prep_models.SimfileMetadata(
                title=song_id,
                artist="test",
                subtitle="",
                music_filename=f"{song_id}.ogg",
                offset_sec=0.0,
                initial_bpm=120.0,
                bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=120.0)],
                selectable=True,
            ),
            charts=[chart],
            default_chart_index=0,
            available_charts=[],
            audio_filename=f"{song_id}.ogg",
            audio_source="music_tag",
            audio_resolved_relpath=f"pack/{song_id}/{song_id}.ogg",
            warnings=[],
        )
        with (song_dir / f"{song_id}.chart.json").open("w", encoding="utf-8") as fh:
            json.dump(pack.as_dict(), fh)

        if with_mel:
            rng = np.random.default_rng(100 + song_idx)
            mel = rng.normal(size=(1500, 80, 3)).astype(np.float32)
            np.save(song_dir / f"{song_id}.ddc_mel.npy", mel)
        if with_mert:
            rng = np.random.default_rng(200 + song_idx)
            mert = rng.normal(size=(1500, mert_dim)).astype(np.float32)
            np.save(song_dir / f"{song_id}.mert.npy", mert)

        entries.append(
            training_index.TrainingIndexEntry(
                split=split,
                normalized_bundle="pack",
                normalized_id=song_id,
                chart_index=0,
                output_relpath=f"pack/{song_id}",
                chart_relpath=f"pack/{song_id}/{song_id}.chart.json",
                audio_relpath=f"pack/{song_id}/{song_id}.ogg",
                difficulty="hard",
                meter=8,
                num_steps=len(rows),
            )
        )

    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.5,
        created_at="2026-11-28T00:00:00Z",
        counts=training_index.TrainingIndexCounts(
            songs={"train": 1, "val": 1},
            rows={"train": 1, "val": 1},
        ),
        entries=entries,
    )
    index_path = root / "training_index_standard.json"
    with index_path.open("w", encoding="utf-8") as fh:
        json.dump(dataclasses.asdict(idx), fh)
    return index_path


def _slice_selection_chart(
    ch: datasets.SelectionChart, length: int
) -> datasets.SelectionChart:
    """Create a fresh SelectionChart sliced cleanly to ``length`` steps."""
    k = max(0, min(int(length), ch.n_steps))
    return datasets.SelectionChart(
        song_key=f"{ch.song_key}_len{k}",
        difficulty=ch.difficulty,
        meter=ch.meter,
        bpm=ch.bpm,
        density=ch.density,
        times_sec=ch.times_sec[:k].copy(),
        beats=ch.beats[:k].copy(),
        arrow_codes=ch.arrow_codes[:k].copy(),
        delta_beat_prev=ch.delta_beat_prev[:k].copy(),
        delta_beat_next=ch.delta_beat_next[:k].copy(),
        beat_phase=ch.beat_phase[:k].copy(),
        hold_states=ch.hold_states[:k].copy(),
        audio_path=ch.audio_path,
        panel_recency=ch.panel_recency[:k].copy()
        if ch.panel_recency is not None
        else None,
        foot_stance=ch.foot_stance[:k].copy() if ch.foot_stance is not None else None,
        _song_audio_loader=ch._song_audio_loader,
    )
