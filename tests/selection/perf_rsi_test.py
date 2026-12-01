"""Tests for PR #18: RSI perf telemetry, fuse_rdrop_batch DDCL parity, ddcl_steps_per_chart."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import pathlib
import tempfile
import unittest
from typing import Literal
from unittest import mock

import numpy as np
import torch

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    hold_state,
    models,
    trainers,
)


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


class PerfRsiAndDdclSpeedupTest(unittest.TestCase):
    """Tests for PR #18 perf telemetry, ddcl_steps_per_chart, and fused R-Drop."""

    def test_ddcl_steps_per_chart_config_and_expand_teacher_probs_parity(self) -> None:
        """Verify ddcl_steps_per_chart validation, grouped sampling, and K4 parity."""
        ds_def = config.SelectionDatasetConfig(training_index_path="unused.json")
        self.assertEqual(ds_def.ddcl_steps_per_chart, 1)
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="unused.json", ddcl_steps_per_chart=0
            )

        # Verify _expand_teacher_probs matches dense mirror_class_distribution <= 1e-6.
        rng = np.random.default_rng(12)
        prob_sub = rng.uniform(0.001, 0.03, size=(7, 64)).astype(np.float16)
        idx_sub = np.stack(
            [
                rng.choice(constants.N_ARROW_CLASSES, size=64, replace=False)
                for _ in range(7)
            ]
        ).astype(np.uint8)
        for m in constants.MIRROR_MODES:
            got = datasets._expand_teacher_probs(prob_sub, idx_sub, mirror_mode=m)
            base_m0 = datasets._expand_teacher_probs(prob_sub, idx_sub, mirror_mode=0)
            ref = hold_state.mirror_class_distribution(base_m0, m)
            np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(got.sum(axis=-1), np.ones((7,)), atol=1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=20, mert_dim=16)
            ds1 = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                context_len=16,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=1,
                batch_size=14,
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            ds4 = dataclasses.replace(ds1, ddcl_steps_per_chart=4)
            loaded = datasets.load_selection_split(ds1, split="train")
            weights = datasets.chart_sampling_weights(loaded)
            datasets.precompute_selection_aux(
                loaded, ds1, include_ddcl_mert_pooled=True
            )
            kd_entries = {
                (ch.song_key, ch.difficulty): datasets.TeacherChartDistribution(
                    n_steps=ch.n_steps,
                    probs=np.full((ch.n_steps, 16), 1.0 / 16.0, dtype=np.float16),
                    top_k_indices=np.tile(
                        np.arange(16, dtype=np.uint8), (ch.n_steps, 1)
                    ),
                )
                for ch in loaded
            }
            tb = datasets.TeacherKdBundle(charts=kd_entries, top_k=16, temperature=1.25)
            batch4 = datasets.sample_ddcl_batch(
                loaded,
                ds4,
                np.random.default_rng(7),
                batch_size=14,
                chart_weights=weights,
                include_future_rhythm=True,
                teacher_bundle=tb,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            self.assertEqual(batch4["prev_tokens"].shape, (14, 16))
            self.assertEqual(batch4["aux"].shape, (14, 16, ds4.aux_dim))
            self.assertEqual(batch4["targets"].shape, (14,))
            self.assertEqual(batch4["future_targets"].shape, (14, 2))
            self.assertEqual(batch4["teacher_probs"].shape, (14, 256))
            self.assertTrue(np.isfinite(batch4["aux"]).all())
            self.assertTrue(np.isfinite(batch4["teacher_probs"]).all())

    def test_ddcl_fuse_rdrop_batch_parity_with_causal_mem_and_mtp2(self) -> None:
        """Verify fuse_rdrop_batch=True == False on DdclSelectionModel+CausalMem+MTP2."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=18, mert_dim=16)
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=4,
                context_len=16,
                batch_size=4,
                mirror_augment=True,
                mirror_modes=(0, 1, 2, 3),
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=32,
                lstm_layers=2,
                lstm_dropout=0.0,
                fc_dims=(48, 32),
                fc_dropout=0.0,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=16,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=16,
                mtp_horizons=2,
            )
            losses_seen: dict[bool, tuple[float, float]] = {}
            weights_seen: dict[bool, list[torch.Tensor]] = {}
            for fused in (False, True):
                out_dir = root / f"run_fused_{int(fused)}"
                exp = config.SelectionExperimentConfig(
                    dataset=ds_cfg,
                    model=mc_cfg,
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        rdrop_kl_weight=0.5,
                        k4_rdrop=True,
                        fuse_rdrop_batch=fused,
                        mtp_loss_weight=0.2,
                        mixed_precision=False,
                        seed=42,
                        model_output_dir=str(out_dir),
                    ),
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    summary = trainers.train_selection(
                        exp, device="cpu", precision="fp32"
                    )
                self.assertTrue(np.isfinite(summary["best_val_loss"]))
                losses_seen[fused] = (
                    float(summary["best_val_loss"]),
                    float(summary["best_val_acc"]),
                )
                mdl, _, _ = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                weights_seen[fused] = [p.detach().clone() for p in mdl.parameters()]
            self.assertAlmostEqual(
                losses_seen[False][0], losses_seen[True][0], places=5
            )
            self.assertAlmostEqual(
                losses_seen[False][1], losses_seen[True][1], places=6
            )
            for p_un, p_fu in zip(weights_seen[False], weights_seen[True], strict=True):
                torch.testing.assert_close(p_un, p_fu, atol=1e-4, rtol=1e-3)

    def test_trainer_telemetry_data_gpu_val_and_perf_warnings(self) -> None:
        """Verify data=/gpu=/val= telemetry and [PERF WARNING] triggers."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=16, mert_dim=16)
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=4,
                context_len=16,
                batch_size=4,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                lstm_dropout=0.0,
                fc_dims=(32, 16),
                fc_dropout=0.0,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
            )
            # 1. rdrop_kl_weight > 0 and fuse_rdrop_batch=False -> R-Drop PERF WARNING.
            buf_unfused = io.StringIO()
            exp_unfused = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=mc_cfg,
                run=config.SelectionRunConfig(
                    epoch=2,
                    steps_per_epoch=2,
                    eval_every_epochs=2,
                    rdrop_kl_weight=0.5,
                    fuse_rdrop_batch=False,
                    mixed_precision=False,
                    model_output_dir=str(root / "unfused_warn"),
                ),
            )
            with contextlib.redirect_stdout(buf_unfused):
                trainers.train_selection(exp_unfused, device="cpu", precision="fp32")
            out1 = buf_unfused.getvalue()
            self.assertIn("[PERF WARNING]", out1)
            self.assertIn("fuse_rdrop_batch=False", out1)
            self.assertIn("[ep 001/002]", out1)
            self.assertIn("[ep 002/002]", out1)
            for line in out1.splitlines():
                if line.startswith("[ep "):
                    self.assertIn("data=", line)
                    self.assertIn("gpu=", line)
                    self.assertIn("val=", line)

            # 2. Simulated >30% data stall with train_step_s >= 5s -> stall PERF WARNING.
            # Epoch 1 (steps_per_epoch=1): perf_counter calls:
            # t0=0.0, t_wait0=0.0, data_end=4.0, t_gpu0=4.0, gpu_end=6.0, t_wait0=6.0,
            # t_sync0=6.0, sync_end=6.0, t_val0=6.0, val_end=7.0, elapsed=7.0
            fake_clock = iter([0.0, 0.0, 4.0, 4.0, 6.0, 6.0, 6.0, 6.0, 6.0, 7.0, 7.0])
            last_t = [7.0]

            def _fake_perf() -> float:
                try:
                    last_t[0] = next(fake_clock)
                except StopIteration:
                    last_t[0] += 0.1
                return last_t[0]

            buf_stall = io.StringIO()
            exp_fused = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=mc_cfg,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    rdrop_kl_weight=0.5,
                    fuse_rdrop_batch=True,
                    mixed_precision=False,
                    model_output_dir=str(root / "stall_warn"),
                ),
            )
            with (
                mock.patch.object(
                    trainers.time, "perf_counter", side_effect=_fake_perf
                ),
                contextlib.redirect_stdout(buf_stall),
            ):
                trainers.train_selection(exp_fused, device="cpu", precision="fp32")
            out2 = buf_stall.getvalue()
            self.assertNotIn("fuse_rdrop_batch=False", out2)
            self.assertIn("[PERF WARNING] epoch 1: CPU data stall", out2)
            self.assertIn("data=4.0s gpu=2.0s val=1.0s", out2)

    def test_wave6b_d12_fast_configs_validate_and_build(self) -> None:
        """Verify Wave-6b D12 fast 2nd-seed configs validate & enable PR #18 speedups."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_dir = repo_root / "configs" / "selection"
        specs = (
            (
                "ddcl_mert_allpad_xxl_768u_ctx256_s10_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv4_s42_cos52.json",
                42,
                256,
            ),
            (
                "ddcl_mert_allpad_xl_ctx160_s10_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv4_s123_cos48.json",
                123,
                160,
            ),
        )
        for fname, exp_seed, exp_ctx in specs:
            p = cfg_dir / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            exp = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(exp.model.model_type, constants.MODEL_TYPE_DDCL)
            self.assertTrue(exp.model.use_causal_song_memory)
            self.assertEqual(exp.model.mtp_horizons, 2)
            self.assertEqual(exp.dataset.context_len, exp_ctx)
            self.assertEqual(exp.dataset.ddcl_steps_per_chart, 4)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertEqual(exp.run.seed, exp_seed)
            self.assertEqual(
                exp.run.kd_teacher_logits_path,
                "data/allpad_kd_teacher_v4/allpad_w5_k4_top64.npz",
            )
            self.assertAlmostEqual(exp.run.kd_temperature, 1.25)
            self.assertAlmostEqual(exp.run.kd_kl_weight, 0.65)
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, p.stem)
            mdl = models.build_selection_model(exp)
            self.assertIsInstance(mdl, models.DdclSelectionModel)


if __name__ == "__main__":
    unittest.main()
