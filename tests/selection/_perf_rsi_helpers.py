"""Shared synthetic dataset helpers for RSI and DDCL performance tests."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Literal

import numpy as np

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index


def _arrow_code(row: str) -> int:
    return int(row, 4)


def _write_tiny_mert_dataset(
    root: pathlib.Path,
    *,
    n_steps: int = 20,
    mert_dim: int = 16,
) -> pathlib.Path:
    """Create a tiny train/val MERT dataset for PR #18 unit tests."""
    corpus_root = root / "corpus"
    bundle = "pr18_pack"
    patterns = (
        ("1000", "0100", "0010", "0001", "2000", "0100", "3000", "1001"),
        ("0001", "0010", "0100", "1000", "0020", "1000", "0030", "0110"),
    )
    specs: tuple[tuple[str, Literal["train", "val"]], ...] = (
        ("song_tr0", "train"),
        ("song_tr1", "train"),
        ("song_val0", "val"),
    )
    entries: list[training_index.TrainingIndexEntry] = []
    for idx_i, (song_id, split) in enumerate(specs):
        song_dir = corpus_root / bundle / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        (song_dir / f"{song_id}.ogg").write_bytes(b"")
        pat = patterns[idx_i % len(patterns)]
        rows = [pat[i % len(pat)] for i in range(n_steps)]
        times = [0.25 * (i + 1) for i in range(n_steps)]
        codes = [_arrow_code(r) for r in rows]

        chart = prep_models.ParsedChart(
            summary=prep_models.ChartSummary(
                stepstype="dance-single",
                difficulty="hard",
                difficulty_kind="standard",
                meter=8,
                chart_name="",
                credit="",
                num_steps=n_steps,
            ),
            times_sec=times,
            arrow_rows=rows,
            column_codes=codes,
        )
        pack = prep_models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle=bundle,
            normalized_id=song_id,
            source_pack_relpath=f"{bundle}/{song_id}",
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
            audio_resolved_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
            warnings=[],
        )
        with (song_dir / f"{song_id}.chart.json").open("w", encoding="utf-8") as fh:
            json.dump(pack.as_dict(), fh)

        rng = np.random.default_rng(900 + idx_i)
        np.save(
            song_dir / f"{song_id}.mert.npy",
            rng.normal(size=(900, mert_dim)).astype(np.float32),
        )
        entries.append(
            training_index.TrainingIndexEntry(
                split=split,
                normalized_bundle=bundle,
                normalized_id=song_id,
                chart_index=0,
                output_relpath=f"{bundle}/{song_id}",
                chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
                audio_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
                difficulty="hard",
                meter=8,
                num_steps=n_steps,
            )
        )
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(corpus_root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.33,
        created_at="2026-12-01T00:00:00Z",
        counts=training_index.TrainingIndexCounts(
            songs={"train": 2, "val": 1},
            rows={"train": 2, "val": 1},
        ),
        entries=entries,
    )
    idx_path = corpus_root / "training_index.json"
    with idx_path.open("w", encoding="utf-8") as fh:
        json.dump(dataclasses.asdict(idx), fh)
    return idx_path
