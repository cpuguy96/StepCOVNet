"""Shared two-corpus dataset builders for k4_gla tests."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Literal

import numpy as np

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import (
    config,
    constants,
)


def _arrow_code(row: str) -> int:
    return int(row, 4)


def _make_full_feature_dataset_cfg(
    **overrides: object,
) -> config.SelectionDatasetConfig:
    params: dict[str, object] = {
        "training_index_path": "unused.json",
        "audio_feature_type": constants.AUDIO_TYPE_MERT,
        "audio_radius": 2,
        "context_len": 16,
        "mirror_augment": True,
        "mirror_modes": (0,),
        "use_beat_phase": True,
        "use_hold_state_input": True,
        "use_panel_recency_input": True,
        "use_density_input": True,
        "use_difficulty_input": True,
        "use_mert_accent_input": True,
        "use_motif_input": True,
        "motif_version": 3,
        "use_motif_v3_prev_cont": True,
        "use_motif_v3_rhythm_context": True,
        "use_future_rhythm_lookahead": True,
        "use_foot_stance_input": True,
        "use_sustain_to_next_input": True,
    }
    params.update(overrides)
    return config.SelectionDatasetConfig(**params)  # type: ignore[arg-type]


def _write_two_corpus_dataset(
    root: pathlib.Path,
    *,
    n_steps_short: int = 12,
    n_steps_long: int = 20,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Create a tiny synthetic two-corpus dataset for CPU e2e train/eval tests."""
    final_root = root / "final_data"
    frax_root = root / "literature_fraxtil_orig"
    patterns = (
        ("1000", "0100", "0010", "0001", "2000", "0100", "3000", "1001"),
        ("0001", "0010", "0100", "1000", "0020", "1000", "0030", "0110"),
    )

    def _make_split(
        corpus_root: pathlib.Path,
        bundle: str,
        specs: tuple[tuple[str, Literal["train", "val"], int], ...],
        index_name: str,
    ) -> pathlib.Path:
        entries: list[training_index.TrainingIndexEntry] = []
        for idx_i, (song_id, split, n_steps) in enumerate(specs):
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

            rng = np.random.default_rng(700 + idx_i + len(song_id))
            np.save(
                song_dir / f"{song_id}.mert.npy",
                rng.normal(size=(700, 16)).astype(np.float32),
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
            val_fraction=0.5,
            created_at="2026-12-01T00:00:00Z",
            counts=training_index.TrainingIndexCounts(
                songs={"train": 1, "val": 2},
                rows={"train": 1, "val": 2},
            ),
            entries=entries,
        )
        out_path = corpus_root / index_name
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(dataclasses.asdict(idx), fh)
        return out_path

    final_idx = _make_split(
        final_root,
        "pack_a",
        (
            ("tr_a", "train", n_steps_short),
            ("va_a_short", "val", n_steps_short),
            ("va_a_long", "val", n_steps_long),
        ),
        "training_index.json",
    )
    frax_idx = _make_split(
        frax_root,
        "fraxtil",
        (
            ("tr_f", "train", n_steps_short),
            ("va_f_short", "val", n_steps_short),
            ("va_f_long", "val", n_steps_long),
        ),
        "training_index_standard.json",
    )
    return final_idx, frax_idx
