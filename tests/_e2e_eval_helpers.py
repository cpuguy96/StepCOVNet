"""Shared synthetic song-pack, manifest, and wrapper helpers for E2E eval tests."""

import dataclasses
import functools
import io
import json
import pathlib

import numpy as np
import soundfile as sf

from stepcovnet import generator
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import config as sel_config
from stepcovnet.selection import constants as sel_constants
from stepcovnet.selection import models as sel_models


def _make_chart_pack(
    *,
    bundle: str,
    song_id: str,
    bpm: float = 120.0,
    charts_spec: list[tuple[str, int, list[float], list[str]]],
) -> prep_models.ParsedSongPack:
    charts = []
    for diff, meter, times, rows in charts_spec:
        codes = [int(r, 4) for r in rows]
        charts.append(
            prep_models.ParsedChart(
                summary=prep_models.ChartSummary(
                    stepstype="dance-single",
                    difficulty=diff,
                    difficulty_kind="standard",
                    meter=meter,
                    chart_name="",
                    credit="",
                    num_steps=len(codes),
                ),
                times_sec=times,
                arrow_rows=rows,
                column_codes=codes,
            )
        )
    return prep_models.ParsedSongPack(
        schema_version=1,
        normalized_bundle=bundle,
        normalized_id=song_id,
        source_pack_relpath=f"{bundle}/{song_id}",
        source_simfile=f"{song_id}.sm",
        metadata=prep_models.SimfileMetadata(
            title=song_id,
            artist="Test",
            subtitle="",
            music_filename=f"{song_id}.ogg",
            offset_sec=0.0,
            initial_bpm=bpm,
            bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=bpm)],
            selectable=True,
        ),
        charts=charts,
        default_chart_index=len(charts) - 1,
        available_charts=[],
        audio_filename=f"{song_id}.ogg",
        audio_source="music_tag",
        audio_resolved_relpath=f"{song_id}.ogg",
        warnings=[],
    )


@functools.lru_cache(maxsize=1)
def _tiny_valid_ogg_bytes() -> bytes:
    """Return a minimal valid Ogg Vorbis payload so soundfile decodes without audioread fallback."""
    buf = io.BytesIO()
    sf.write(
        buf, np.zeros(1024, dtype=np.float32), 22050, format="OGG", subtype="VORBIS"
    )
    return buf.getvalue()


def _write_temp_manifest(
    root: pathlib.Path,
    *,
    manifest_name: str,
    songs: list[tuple[str, str, list[tuple[str, int, list[float], list[str]]]]],
) -> pathlib.Path:
    entries: list[training_index.TrainingIndexEntry] = []
    ogg_bytes = _tiny_valid_ogg_bytes()
    for bundle, song_id, charts_spec in songs:
        song_dir = root / bundle / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        audio_rel = f"{bundle}/{song_id}/{song_id}.ogg"
        chart_rel = f"{bundle}/{song_id}/{song_id}.chart.json"
        (root / audio_rel).write_bytes(ogg_bytes)
        pack = _make_chart_pack(bundle=bundle, song_id=song_id, charts_spec=charts_spec)
        (root / chart_rel).write_text(
            json.dumps(pack.as_dict(), indent=2), encoding="utf-8"
        )
        for c_idx, (diff, meter, times, _rows) in enumerate(charts_spec):
            entries.append(
                training_index.TrainingIndexEntry(
                    split=training_index.SPLIT_VAL,
                    normalized_bundle=bundle,
                    normalized_id=song_id,
                    chart_index=c_idx,
                    output_relpath=f"{bundle}/{song_id}",
                    difficulty=diff,
                    meter=meter,
                    num_steps=len(times),
                    audio_relpath=audio_rel,
                    chart_relpath=chart_rel,
                )
            )
    idx = training_index.TrainingIndex(
        schema_version=1,
        output_dir=str(root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.2,
        created_at="2026-12-05T00:00:00Z",
        counts=training_index.TrainingIndexCounts(
            songs={"train": 0, "val": len(songs)},
            rows={"train": 0, "val": len(entries)},
        ),
        entries=entries,
    )
    idx_path = root / manifest_name
    idx_path.write_text(json.dumps(dataclasses.asdict(idx), indent=2), encoding="utf-8")
    return idx_path


def _tiny_arrow_wrapper() -> generator.SelectionArrowModelWrapper:
    exp = sel_config.SelectionExperimentConfig(
        dataset=sel_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="none",
            context_len=8,
        ),
        model=sel_config.SelectionModelConfig(
            model_type=sel_constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            dropout_rate=0.0,
            use_abs_pos=False,
        ),
        run=sel_config.SelectionRunConfig(),
    )
    return generator.SelectionArrowModelWrapper(
        model=sel_models.build_selection_model(exp).eval(),
        experiment=exp,
    )


def _healthy_summary() -> dict[str, object]:
    return {
        "ev_f1_20ms": 0.85,
        "matched_note_kind_acc": 0.90,
        "note_kind_dist_match": 0.98,
        "arrow_dist_match": 0.97,
        "density_ratio": 1.0,
        "hold_start_rate": 0.04,
        "gt_hold_start_rate": 0.04,
        "jump_rate": 0.05,
        "gt_jump_rate": 0.05,
        "crossover_rate": 0.06,
        "gt_crossover_rate": 0.06,
        "jack_rate": 0.01,
        "gt_jack_rate": 0.01,
        "doublestep_rate": 0.001,
        "gt_doublestep_rate": 0.001,
        "fast_jack_rate": 0.005,
        "gt_fast_jack_rate": 0.005,
        "panel_entropy": 0.99,
        "gt_panel_entropy": 0.995,
        "n_violations": 0,
        "max_same_panel_streak": 3,
        "n_monotonicity_pairs": 4,
        "pack_monotonicity_rate": 1.0,
    }
