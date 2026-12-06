from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    models,
    trainers,
)
from tests.selection._selection_test_helpers import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _arrow_code,
    _write_synthetic_selection_dataset,
)


class SelectionDatasetFilteringAndSourcesTest(unittest.TestCase):
    def test_bundle_filtering_include_and_exclude(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            entries: list[training_index.TrainingIndexEntry] = []
            bundles = (
                "itl_online_2026",
                "vocaloid_project_pad_pack_4th",
                "mizuki_s_simfiles",
            )
            rows = ["1000", "0100", "0010", "0001"] * 3
            times = [0.5 * (i + 1) for i in range(len(rows))]
            codes = [_arrow_code(r) for r in rows]
            for b_idx, bundle in enumerate(bundles):
                song_id = f"song_{b_idx}"
                song_dir = root / bundle / song_id
                song_dir.mkdir(parents=True, exist_ok=True)
                (song_dir / f"{song_id}.ogg").write_bytes(b"")
                chart = prep_models.ParsedChart(
                    summary=prep_models.ChartSummary(
                        stepstype="dance-single",
                        difficulty="hard",
                        difficulty_kind="standard",
                        meter=10,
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
                        bpm_segments=[
                            prep_models.BpmSegment(start_beat=0.0, bpm=120.0)
                        ],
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
                with (song_dir / f"{song_id}.chart.json").open(
                    "w", encoding="utf-8"
                ) as fh:
                    json.dump(pack.as_dict(), fh)
                entries.append(
                    training_index.TrainingIndexEntry(
                        split="train",
                        normalized_bundle=bundle,
                        normalized_id=song_id,
                        chart_index=0,
                        output_relpath=f"{bundle}/{song_id}",
                        chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
                        audio_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
                        difficulty="hard",
                        meter=10,
                        num_steps=len(rows),
                    )
                )
            idx = training_index.TrainingIndex(
                schema_version=prep_constants.SCHEMA_VERSION,
                output_dir=str(root),
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=42,
                val_fraction=0.2,
                created_at="2026-11-29T00:00:00Z",
                counts=training_index.TrainingIndexCounts(
                    songs={"train": 3},
                    rows={"train": 3},
                ),
                entries=entries,
            )
            index_path = root / "training_index_standard.json"
            with index_path.open("w", encoding="utf-8") as fh:
                json.dump(dataclasses.asdict(idx), fh)

            ds_inc = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                include_bundles=("itl_online_2026", "vocaloid_project_pad_pack_4th"),
            )
            charts_inc = datasets.load_selection_split(ds_inc, split="train")
            self.assertEqual(
                [c.song_key for c in charts_inc],
                ["itl_online_2026/song_0", "vocaloid_project_pad_pack_4th/song_1"],
            )

            ds_exc = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                exclude_bundles=("mizuki_s_simfiles",),
            )
            charts_exc = datasets.load_selection_split(ds_exc, split="train")
            self.assertEqual(
                [c.song_key for c in charts_exc],
                ["itl_online_2026/song_0", "vocaloid_project_pad_pack_4th/song_1"],
            )

            ds_both = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                include_bundles=("itl_online_2026", "mizuki_s_simfiles"),
                exclude_bundles=("mizuki_s_simfiles",),
            )
            charts_both = datasets.load_selection_split(ds_both, split="train")
            self.assertEqual(
                [c.song_key for c in charts_both], ["itl_online_2026/song_0"]
            )

            ds_empty = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                include_bundles=("nonexistent_pack",),
            )
            with self.assertRaises(ValueError):
                datasets.load_selection_split(ds_empty, split="train")

            # Test exclude_difficulties (case-insensitive) and exclude_normalized_ids
            # Add an "edit" chart on song_0 alongside its "hard" chart
            song0_dir = root / "itl_online_2026" / "song_0"
            song0_pack = prep_models.load_parsed_song(root, "itl_online_2026", "song_0")
            edit_chart = prep_models.ParsedChart(
                summary=prep_models.ChartSummary(
                    stepstype="dance-single",
                    difficulty="edit",
                    difficulty_kind="standard",
                    meter=12,
                    chart_name="special",
                    credit="",
                    num_steps=len(rows),
                ),
                times_sec=times,
                arrow_rows=rows,
                column_codes=codes,
            )
            song0_pack.charts.append(edit_chart)
            with (song0_dir / "song_0.chart.json").open("w", encoding="utf-8") as fh:
                json.dump(song0_pack.as_dict(), fh)
            entries.append(
                training_index.TrainingIndexEntry(
                    split="train",
                    normalized_bundle="itl_online_2026",
                    normalized_id="song_0",
                    chart_index=1,
                    output_relpath="itl_online_2026/song_0",
                    chart_relpath="itl_online_2026/song_0/song_0.chart.json",
                    audio_relpath="itl_online_2026/song_0/song_0.ogg",
                    difficulty="edit",
                    meter=12,
                    num_steps=len(rows),
                )
            )
            with index_path.open("w", encoding="utf-8") as fh:
                json.dump(dataclasses.asdict(idx), fh)

            ds_filtered = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                exclude_bundles=("mizuki_s_simfiles",),
                exclude_difficulties=("Edit",),
                exclude_normalized_ids=("song_1",),
            )
            charts_filtered = datasets.load_selection_split(ds_filtered, split="train")
            self.assertEqual(
                [(c.song_key, c.difficulty) for c in charts_filtered],
                [("itl_online_2026/song_0", "hard")],
            )
            self.assertEqual(
                config.SelectionDatasetConfig.from_dict(
                    ds_filtered.as_dict()
                ).as_dict(),
                ds_filtered.as_dict(),
            )

    def test_extra_sources_merges_multiple_roots_without_collision_and_filters(self):
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json",
                extra_sources=(("only_one",),),  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json",
                extra_sources=(("idx2.json", "   "),),
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            root_a = root / "corpus_a"
            root_b = root / "corpus_b"
            rows = ["1000", "0100", "0010", "0001"] * 3
            times = [0.5 * (i + 1) for i in range(len(rows))]
            codes = [_arrow_code(r) for r in rows]

            def _build_corpus(
                c_root: pathlib.Path,
                specs: list[tuple[str, str, str, float, float]],
            ) -> pathlib.Path:
                entries: list[training_index.TrainingIndexEntry] = []
                for bundle, song_id, diff, bpm_val, mert_fill in specs:
                    song_dir = c_root / bundle / song_id
                    song_dir.mkdir(parents=True, exist_ok=True)
                    (song_dir / f"{song_id}.ogg").write_bytes(b"")
                    chart = prep_models.ParsedChart(
                        summary=prep_models.ChartSummary(
                            stepstype="dance-single",
                            difficulty=diff,
                            difficulty_kind="standard",
                            meter=10,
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
                            initial_bpm=bpm_val,
                            bpm_segments=[
                                prep_models.BpmSegment(start_beat=0.0, bpm=bpm_val)
                            ],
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
                    with (song_dir / f"{song_id}.chart.json").open(
                        "w", encoding="utf-8"
                    ) as fh:
                        json.dump(pack.as_dict(), fh)
                    mert = np.full(
                        (1000, constants.MERT_DIM), mert_fill, dtype=np.float32
                    )
                    np.save(song_dir / f"{song_id}.mert.npy", mert)
                    entries.append(
                        training_index.TrainingIndexEntry(
                            split="train",
                            normalized_bundle=bundle,
                            normalized_id=song_id,
                            chart_index=0,
                            output_relpath=f"{bundle}/{song_id}",
                            chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
                            audio_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
                            difficulty=diff,
                            meter=10,
                            num_steps=len(rows),
                        )
                    )
                idx = training_index.TrainingIndex(
                    schema_version=prep_constants.SCHEMA_VERSION,
                    output_dir=str(c_root),
                    split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                    split_seed=42,
                    val_fraction=0.2,
                    created_at="2026-11-29T00:00:00Z",
                    counts=training_index.TrainingIndexCounts(
                        songs={"train": len(specs)},
                        rows={"train": len(specs)},
                    ),
                    entries=entries,
                )
                idx_path = c_root / "training_index_standard.json"
                with idx_path.open("w", encoding="utf-8") as fh:
                    json.dump(dataclasses.asdict(idx), fh)
                return idx_path

            # Intentionally collide ("pack", "shared_song") across root_a and root_b!
            idx_a = _build_corpus(
                root_a,
                [
                    ("pack", "shared_song", "hard", 120.0, 1.0),
                    ("pack", "only_a", "challenge", 140.0, 2.0),
                ],
            )
            idx_b = _build_corpus(
                root_b,
                [
                    ("pack", "shared_song", "hard", 180.0, 3.0),
                    ("mizuki_s_simfiles", "kb_song", "hard", 150.0, 4.0),
                    ("itl_online_2026", "pad_edit", "edit", 160.0, 5.0),
                ],
            )

            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_a),
                data_root=str(root_a),
                extra_sources=((str(idx_b), str(root_b)),),
                audio_feature_type="mert",
                exclude_bundles=("mizuki_s_simfiles",),
                exclude_difficulties=("edit",),
            )
            # JSON & dict roundtrip preserves extra_sources
            cfg_json = root / "multi_src.json"
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(),
                run=config.SelectionRunConfig(),
            )
            exp.to_json(cfg_json)
            reloaded = config.SelectionExperimentConfig.from_json(cfg_json)
            self.assertEqual(reloaded.as_dict(), exp.as_dict())
            self.assertEqual(
                reloaded.dataset.extra_sources, ((str(idx_b), str(root_b)),)
            )

            charts = datasets.load_selection_split(reloaded.dataset, split="train")
            self.assertEqual(len(charts), 3)
            self.assertEqual(
                [(c.song_key, c.bpm) for c in charts],
                [
                    ("pack/shared_song", 120.0),
                    ("pack/only_a", 140.0),
                    ("pack/shared_song", 180.0),
                ],
            )
            self.assertTrue(charts[0].audio_path.startswith(str(root_a)))
            self.assertTrue(charts[2].audio_path.startswith(str(root_b)))
            aud0 = charts[0].load_song_audio()
            aud2 = charts[2].load_song_audio()
            assert aud0 is not None and aud2 is not None
            self.assertAlmostEqual(float(aud0[0, 0]), 1.0, places=3)
            self.assertAlmostEqual(float(aud2[0, 0]), 3.0, places=3)

            # max_train_songs caps across merged (root, song) entries
            ds_cap = dataclasses.replace(reloaded.dataset, max_train_songs=2)
            charts_cap = datasets.load_selection_split(ds_cap, split="train")
            self.assertEqual(len(charts_cap), 2)

    def test_audio_cache_dtype_float16_preserved_through_batch_and_train_eval(
        self,
    ) -> None:
        """float16 RAM cache stays float16 through CPU gather and works on fp32 train/eval."""
        times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        song_fp16 = np.ones((250, 8), dtype=np.float16)
        song_fp32 = np.ones((250, 8), dtype=np.float32)
        win16 = datasets.gather_step_audio_windows(song_fp16, times, radius=2)
        win32 = datasets.gather_step_audio_windows(song_fp32, times, radius=2)
        self.assertEqual(win16.dtype, np.float16)
        self.assertEqual(win32.dtype, np.float32)
        self.assertEqual(
            datasets.gather_step_audio_windows(song_fp16, times[:0], radius=2).dtype,
            np.float16,
        )
        self.assertEqual(datasets.corrupt_step_audio(win16, "zeros").dtype, np.float16)
        self.assertEqual(
            datasets.corrupt_step_audio(win16, "shuffle").dtype, np.float16
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            # Check DDCL & ITGPT with float16 MERT cache -> float16 batches -> clean fp32 train/eval/gen.
            for model_type, out_name, extra_mc in (
                (
                    constants.MODEL_TYPE_DDCL,
                    "ddcl_fp16_cache",
                    {
                        "lstm_units": 16,
                        "lstm_layers": 1,
                        "convlstm_filters": (4, 8),
                        "fc_dims": (16, 16),
                        "fc_dropout": 0.0,
                        "lstm_dropout": 0.0,
                        "mert_dim": _SMALL_MERT_DIM,
                        "ddcl_mert_hidden_dim": _SMALL_DDCL_MERT_HIDDEN,
                    },
                ),
                (
                    constants.MODEL_TYPE_ITGPT,
                    "itgpt_fp16_cache",
                    {
                        "d_model": 16,
                        "n_heads": 2,
                        "n_audio_layers": 1,
                        "n_pre_cross_layers": 1,
                        "n_cross_layers": 1,
                        "n_post_cross_layers": 1,
                        "dropout_rate": 0.0,
                        "audio_dropout": 0.0,
                        "use_aligned_audio_fusion": True,
                        "use_abs_pos": False,
                        "mert_dim": _SMALL_MERT_DIM,
                    },
                ),
            ):
                out_dir = root / out_name
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(index_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=3,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                        audio_cache_dtype="float16",
                    ),
                    model=config.SelectionModelConfig(
                        model_type=model_type, **extra_mc
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=1,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                    ),
                )
                val_charts = datasets.load_selection_split(exp.dataset, split="val")
                if model_type == constants.MODEL_TYPE_DDCL:
                    batch = datasets.build_ddcl_step_examples(
                        val_charts[0], np.array([0, 1], dtype=np.int64), exp.dataset
                    )
                    self.assertEqual(batch["past_audio"].dtype, np.float16)
                    self.assertEqual(batch["future_audio"].dtype, np.float16)
                summary = trainers.train_selection(exp, device="cpu", precision="fp32")
                self.assertTrue(np.isfinite(summary["best_val_loss"]))
                trained, _, _ = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                rep = evaluation.evaluate_selection_charts(
                    trained, val_charts, exp, device=torch.device("cpu")
                )
                self.assertTrue(np.isfinite(rep["micro"]["loss"]))
                gen = evaluation.generate_chart_autoregressive(
                    trained, val_charts[0], exp, device=torch.device("cpu"), greedy=True
                )
                self.assertEqual(gen.shape, (val_charts[0].n_steps,))


if __name__ == "__main__":
    unittest.main()
