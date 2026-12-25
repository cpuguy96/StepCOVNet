from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.stacking import meta_stacker_training
from stepcovnet.stacking.ensemble import cache as ensemble_cache
from stepcovnet.stage2 import config, constants, datasets
from tools.campaign import harvest_selection_run


def _arrow_code(row: str) -> int:
    return int(row, 4)


def _write_val_dataset(
    root: pathlib.Path,
) -> tuple[pathlib.Path, config.SelectionDatasetConfig]:
    entries: list[training_index.TrainingIndexEntry] = []
    songs = [
        ("song_a", ("1000", "0100", "2000", "0100", "3000", "1001", "0010", "0001")),
        ("song_b", ("0001", "0010", "0020", "1000", "0030", "0110", "1000", "0100")),
    ]
    data_dir = root / "data"
    for song_id, pat in songs:
        song_dir = data_dir / "pack" / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        rows = list(pat * 2)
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
        chart_path = song_dir / f"{song_id}.chart.json"
        chart_path.write_text(json.dumps(pack.as_dict()), encoding="utf-8")
        entries.append(
            training_index.TrainingIndexEntry(
                split="val",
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
        output_dir=str(data_dir),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.5,
        created_at="2026-11-28T00:00:00Z",
        counts=training_index.TrainingIndexCounts(
            songs={"train": 0, "val": 2},
            rows={"train": 0, "val": 2},
        ),
        entries=entries,
    )
    idx_path = data_dir / "training_index.json"
    idx_path.write_text(json.dumps(dataclasses.asdict(idx)), encoding="utf-8")
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="data/training_index.json",
        data_root="data",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
    )
    return idx_path, ds_cfg


def _make_fake_logits(
    ref_charts: list[datasets.SelectionChart],
    *,
    boost: float,
    seed: int,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    for ch in ref_charts:
        arr = rng.normal(
            scale=0.3, size=(ch.n_steps, constants.N_ARROW_CLASSES)
        ).astype(np.float32)
        rows = np.arange(ch.n_steps, dtype=np.int64)
        arr[rows, ch.arrow_codes] += float(boost)
        out.append(arr)
    return out


class HarvestSelectionRunTest(unittest.TestCase):
    def test_discover_unique_checkpoints_dedup_and_empty_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = pathlib.Path(tmp) / "run_a"
            run_dir.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                harvest_selection_run.discover_unique_checkpoints(run_dir)

            (run_dir / "best.pt").write_bytes(b"ckpt-alpha")
            (run_dir / "best_acc.pt").write_bytes(b"ckpt-alpha")
            (run_dir / "best_ema.pt").write_bytes(b"ckpt-beta")
            unique, dups = harvest_selection_run.discover_unique_checkpoints(run_dir)
            self.assertEqual([p.name for p in unique], ["best.pt", "best_ema.pt"])
            self.assertEqual(dups, {"best_acc.pt": "best.pt"})

    def test_sync_run_artifacts_and_pull_drive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            colab = root / "experiments" / "colab" / "run_sync"
            colab.mkdir(parents=True)
            (colab / "best.pt").write_bytes(b"weights")
            (colab / "metrics.json").write_text("{}", encoding="utf-8")
            (colab / "train.log").write_text("epoch 1\n", encoding="utf-8")
            (colab / "ignored.png").write_bytes(b"png")

            dest, copied = harvest_selection_run.sync_run_artifacts("run_sync", root)
            self.assertEqual(dest, root / "models" / "selection" / "run_sync")
            self.assertEqual(
                sorted(p.name for p in copied),
                ["best.pt", "metrics.json", "train.log"],
            )
            self.assertFalse((dest / "ignored.png").exists())

            _, copied_again = harvest_selection_run.sync_run_artifacts("run_sync", root)
            self.assertEqual(copied_again, [])

            explicit_src = root / "explicit_src"
            explicit_src.mkdir()
            (explicit_src / "best.pt").write_bytes(b"explicit")
            _, copied_exp = harvest_selection_run.sync_run_artifacts(
                "run_exp", root, source_dir="explicit_src"
            )
            self.assertEqual([p.name for p in copied_exp], ["best.pt"])

            with self.assertRaises(FileNotFoundError):
                harvest_selection_run.sync_run_artifacts(
                    "run_sync", root, source_dir="missing_dir"
                )

            with (
                mock.patch.object(
                    harvest_selection_run.shutil,
                    "which",
                    autospec=True,
                    return_value=None,
                ),
                mock.patch.object(
                    harvest_selection_run.pathlib.Path,
                    "is_file",
                    autospec=True,
                    return_value=False,
                ),
                self.assertRaises(FileNotFoundError),
            ):
                harvest_selection_run.sync_run_artifacts(
                    "run_no_rclone", root, pull_drive=True
                )

            def _fake_rclone(cmd: list[str], *, check: bool) -> None:
                self.assertTrue(check)
                self.assertEqual(cmd[1], "copy")
                self.assertIn("runs/run_drive", cmd[2])
                dst_dir = pathlib.Path(cmd[3])
                dst_dir.mkdir(parents=True, exist_ok=True)
                (dst_dir / "best.pt").write_bytes(b"pulled")

            with (
                mock.patch.object(
                    harvest_selection_run.shutil,
                    "which",
                    autospec=True,
                    return_value=str(colab / "best.pt"),
                ),
                mock.patch.object(
                    harvest_selection_run.subprocess,
                    "run",
                    autospec=True,
                    side_effect=_fake_rclone,
                ),
            ):
                d_drive, c_drive = harvest_selection_run.sync_run_artifacts(
                    "run_drive", root, pull_drive=True
                )
            self.assertEqual([p.name for p in c_drive], ["best.pt"])
            self.assertTrue((d_drive / "best.pt").is_file())

    def test_load_base_checkpoints_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(FileNotFoundError):
                harvest_selection_run.load_base_checkpoints(root)

            bad_stacker = root / "bad.pt"
            torch.save({"extra": {}}, bad_stacker)
            with self.assertRaises(ValueError):
                harvest_selection_run.load_base_checkpoints(
                    root, meta_stacker_path="bad.pt"
                )

            override = harvest_selection_run.load_base_checkpoints(
                root, base_checkpoints=["models/a.pt", "models/b.pt"]
            )
            self.assertEqual(override, [root / "models/a.pt", root / "models/b.pt"])

    def test_cli_skip_cache_solo_slsqp_and_cache_invoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, ds_cfg = _write_val_dataset(root)
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_DDCL),
                run=config.SelectionRunConfig(model_output_dir=str(root / "ckpts")),
            )
            payload = {"experiment": exp.as_dict()}

            base_rel = [
                "models/selection/base0/best.pt",
                "models/selection/base1/best_acc.pt",
                "models/selection/base2/best_ema.pt",
            ]
            for rel in base_rel[:2]:
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                torch.save(payload, p)
            stacker_p = root / "models/selection/meta_stacker_7m_wave5d.pt"
            stacker_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"extra": {"checkpoints": base_rel}}, stacker_p)

            run_name = "k4_test_new_run"
            colab_run = root / "experiments/colab" / run_name
            colab_run.mkdir(parents=True)
            torch.save(payload, colab_run / "best.pt")
            (colab_run / "best_acc.pt").write_bytes(
                (colab_run / "best.pt").read_bytes()
            )
            torch.save(
                {"experiment": exp.as_dict(), "tag": "ema"}, colab_run / "best_ema.pt"
            )
            (colab_run / "train.log").write_text("done\n", encoding="utf-8")

            abs_ds = config.SelectionDatasetConfig.from_dict(ds_cfg.as_dict())
            abs_ds.training_index_path = str(root / "data/training_index.json")
            abs_ds.data_root = str(root / "data")
            ref_charts = datasets.load_selection_split(abs_ds, split="val")
            sig = ensemble_cache.chart_keys_signature(ref_charts)
            cache_dir = root / "_tmp/logits_cache_94v"

            for i, rel in enumerate(base_rel):
                logits = _make_fake_logits(ref_charts, boost=1.0 + 0.2 * i, seed=10 + i)
                ckpt_p = root / rel
                if ckpt_p.is_file():
                    cp = ensemble_cache.model_logits_cache_path(
                        cache_dir,
                        ckpt_p,
                        split="val",
                        chart_keys_sig=sig,
                        k4_tta=True,
                        k4_tta_keep_step0=False,
                        blend_mode="probs",
                    )
                else:
                    # Verify glob fallback when base checkpoint .pt is absent locally.
                    cp = (
                        cache_dir
                        / f"{ckpt_p.parent.name}_{ckpt_p.stem}_k4_probs_deadbeef.npz"
                    )
                ensemble_cache.save_cached_model_logits(cp, logits)

            best_logits = _make_fake_logits(ref_charts, boost=1.5, seed=99)
            ema_logits = _make_fake_logits(ref_charts, boost=5.0, seed=100)
            dest_run = root / "models/selection" / run_name
            harvest_selection_run.sync_run_artifacts(run_name, root)
            for name, l_arr in (("best.pt", best_logits), ("best_ema.pt", ema_logits)):
                cp = ensemble_cache.model_logits_cache_path(
                    cache_dir,
                    dest_run / name,
                    split="val",
                    chart_keys_sig=sig,
                    k4_tta=True,
                    k4_tta_keep_step0=False,
                    blend_mode="probs",
                )
                ensemble_cache.save_cached_model_logits(cp, l_arr)

            out_json = root / "_tmp/verdict.json"
            buf = io.StringIO()
            with (
                mock.patch.object(
                    harvest_selection_run.subprocess,
                    "run",
                    autospec=True,
                    side_effect=AssertionError("skip_cache must not call subprocess"),
                ),
                contextlib.redirect_stdout(buf),
            ):
                rc = harvest_selection_run.main(
                    [
                        "--run_name",
                        run_name,
                        "--replace_slot",
                        "1",
                        "--skip_cache",
                        "--out_json",
                        str(out_json),
                    ],
                    repo_root=root,
                )
            self.assertEqual(rc, 0)
            summary_lines = buf.getvalue().strip().splitlines()
            self.assertLess(len(summary_lines), 15)
            self.assertIn("best=best_ema.pt", summary_lines[0])
            self.assertIn("3m-swap(s=1):", buf.getvalue())
            self.assertIn("4m(+best):", buf.getvalue())

            verdict = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(verdict["duplicate_aliases"], {"best_acc.pt": "best.pt"})
            self.assertEqual(verdict["best_checkpoint_name"], "best_ema.pt")
            self.assertEqual(set(verdict["solo_metrics"]), {"best.pt", "best_ema.pt"})

            y_all = np.concatenate([ch.arrow_codes for ch in ref_charts])
            expected_ema = meta_stacker_training.compute_logits_metrics(
                np.concatenate(ema_logits, axis=0), y_all
            )
            self.assertAlmostEqual(
                verdict["solo_metrics"]["best_ema.pt"]["nll"],
                expected_ema["nll"],
                places=6,
            )
            self.assertAlmostEqual(sum(verdict["base_slsqp"]["weights"]), 1.0, places=5)
            self.assertAlmostEqual(sum(verdict["swap_slsqp"]["weights"]), 1.0, places=5)
            self.assertAlmostEqual(
                sum(verdict["extended_slsqp"]["weights"]), 1.0, places=5
            )
            self.assertLess(verdict["extended_slsqp"]["delta_vs_base"]["nll"], 0.0)
            self.assertLess(verdict["swap_slsqp"]["delta_vs_base"]["nll"], 0.0)

            with self.assertRaises(ValueError):
                harvest_selection_run.harvest_run(
                    run_name, root, replace_slot=9, skip_cache=True
                )
            with self.assertRaises(FileNotFoundError):
                harvest_selection_run.find_cached_k4_logits(
                    dest_run / "missing.pt", cache_dir, ref_charts, sig
                )
            # Corrupt/unreadable candidate npz returns None and continues (175->173).
            bad_cand = cache_dir / f"{dest_run.name}_bad_k4_probs_000.npz"
            bad_cand.write_bytes(b"not-a-valid-npz")
            with (
                mock.patch.object(
                    harvest_selection_run.ensemble_cache,
                    "try_load_cached_model_logits",
                    return_value=None,
                    autospec=True,
                ),
                self.assertRaises(FileNotFoundError),
            ):
                harvest_selection_run.find_cached_k4_logits(
                    dest_run / "bad.pt", cache_dir, ref_charts, sig
                )
            # load_ref_charts with empty training_index_path & data_root skips setattr (141->140).
            empty_ds = copy.deepcopy(exp.dataset)
            empty_ds.training_index_path = ""
            empty_ds.data_root = ""
            with (
                mock.patch.object(
                    harvest_selection_run.ensemble_cache,
                    "peek_checkpoint_experiment",
                    return_value=types.SimpleNamespace(dataset=empty_ds),
                    autospec=True,
                ),
                mock.patch.object(
                    harvest_selection_run.datasets,
                    "load_selection_split",
                    return_value=ref_charts,
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    harvest_selection_run.load_ref_charts([dest_run / "best.pt"], root),
                    ref_charts,
                )
            with self.assertRaises(FileNotFoundError):
                harvest_selection_run.load_ref_charts([dest_run / "missing.pt"], root)

            with mock.patch.object(
                harvest_selection_run.subprocess, "run", autospec=True
            ) as mock_sub:
                harvest_selection_run.harvest_run(
                    run_name, root, device="cpu", skip_cache=False
                )
            mock_sub.assert_called_once()
            called_cmd = mock_sub.call_args.args[0]
            self.assertIn("--cache_logits_only", called_cmd)
            self.assertIn("--k4_tta_only", called_cmd)
            self.assertIn("cpu", called_cmd)
            # sync_run_artifacts with no source dir & no pull_drive returns (dest, []).
            _, copied_none = harvest_selection_run.sync_run_artifacts(
                "missing_run_xyz", root
            )
            self.assertEqual(copied_none, [])
            # format_summary_packet with swap_slsqp=None.
            verdict_noswap = {
                "run_name": "r",
                "unique_checkpoints": [],
                "duplicate_aliases": [],
                "best_checkpoint_name": "b",
                "solo_metrics": {
                    "b": dict.fromkeys(harvest_selection_run._METRICS, 0.0)
                },
                "base_checkpoints": ["c0"],
                "base_slsqp": {
                    "weights": [1.0],
                    "metrics": dict.fromkeys(harvest_selection_run._METRICS, 0.0),
                },
                "swap_slsqp": None,
                "extended_slsqp": {
                    "weights": [0.5, 0.5],
                    "metrics": dict.fromkeys(harvest_selection_run._METRICS, 0.0),
                    "delta_vs_base": dict.fromkeys(harvest_selection_run._METRICS, 0.0),
                },
            }
            self.assertNotIn(
                "swap", harvest_selection_run.format_summary_packet(verdict_noswap)
            )
            # CLI main() without --out_json.
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                self.assertEqual(
                    harvest_selection_run.main(
                        ["--run_name", run_name, "--skip_cache"], repo_root=root
                    ),
                    0,
                )
            self.assertIn("[harvest]", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
