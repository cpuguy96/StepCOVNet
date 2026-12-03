"""Unit and integration tests for ``stepcovnet.selection`` (DDC, DDCL, ITGPT)."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import pathlib
import shutil
import tempfile
import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch

from scripts import cache_selection_teacher_logits, eval_selection_ensemble
from stepcovnet import metrics
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.ddcl import slots as ddcl_slots
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    losses,
    models,
    motif,
    trainers,
)
from stepcovnet.selection import (
    eval as selection_eval,
)
from stepcovnet.selection import (
    train as selection_train,
)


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


class SelectionConstantsAndHoldStateTest(unittest.TestCase):
    def test_mirror_symmetries_are_involutions_and_preserve_special_tokens(self):
        codes = np.array(
            [
                _arrow_code("1000"),
                _arrow_code("0200"),
                _arrow_code("0030"),
                _arrow_code("1002"),
                constants.START_TOKEN_ID,
                constants.BLANK_TOKEN_ID,
            ],
            dtype=np.int64,
        )
        # Mode 1: L<->R swaps col 0 and col 3
        lr = hold_state.mirror_arrow_codes(codes, 1)
        self.assertEqual(lr[0], _arrow_code("0001"))
        self.assertEqual(lr[1], _arrow_code("0200"))
        self.assertEqual(lr[3], _arrow_code("2001"))
        self.assertEqual(lr[4], constants.START_TOKEN_ID)
        self.assertEqual(lr[5], constants.BLANK_TOKEN_ID)
        # Every mode is its own inverse
        for mode in constants.MIRROR_MODES:
            twice = hold_state.mirror_arrow_codes(
                hold_state.mirror_arrow_codes(codes, mode), mode
            )
            np.testing.assert_array_equal(twice, codes)
        with self.assertRaises(ValueError):
            hold_state.mirror_arrow_codes(codes, 9)

    def test_causal_hold_state_and_valid_mask_guarantee_zero_violations(self):
        seq = np.array(
            [_arrow_code("2000"), _arrow_code("0100"), _arrow_code("3000")],
            dtype=np.int64,
        )
        states = hold_state.compute_causal_hold_states(seq)
        np.testing.assert_array_equal(states[0], [0, 0, 0, 0])
        np.testing.assert_array_equal(states[1], [1, 0, 0, 0])
        np.testing.assert_array_equal(states[2], [1, 0, 0, 0])

        # Random logits decoded with valid_action_mask must produce 0 violations!
        rng = np.random.default_rng(7)
        holding = np.zeros(4, dtype=np.float32)
        emitted: list[int] = []
        n_steps = 80
        for t in range(n_steps):
            logits = rng.normal(size=(constants.N_ARROW_CLASSES,)).astype(np.float32)
            legal = hold_state.valid_action_mask(
                holding, is_last_step=(t == n_steps - 1)
            )
            masked = np.where(legal, logits, -1e9)
            code = int(np.argmax(masked))
            emitted.append(code)
            holding = hold_state.update_hold_state(holding, code)

        violations, _ends, examples = metrics.compute_chart_validity_violations(
            np.asarray(emitted, dtype=np.int64)
        )
        self.assertEqual(violations, 0, f"Unexpected violations: {examples}")
        erg = hold_state.compute_sequence_ergonomics(
            np.asarray(emitted, dtype=np.int64),
            np.full(n_steps, 0.5, dtype=np.float32),
        )
        self.assertEqual(erg["hard_validity"], 1.0)
        self.assertEqual(erg["n_violations"], 0.0)


class SelectionConfigAndLossesTest(unittest.TestCase):
    def test_config_roundtrip_and_validation(self):
        for cfg_name in (
            "ddc_selection_fraxtil_orig.json",
            "ddcl_selection_fraxtil_orig.json",
            "itgpt_selection_fraxtil_orig.json",
        ):
            cfg_path = pathlib.Path("configs/selection") / cfg_name
            loaded = config.SelectionExperimentConfig.from_json(cfg_path)
            with tempfile.TemporaryDirectory() as tmp:
                out_json = pathlib.Path(tmp) / "roundtrip.json"
                loaded.to_json(out_json)
                reloaded = config.SelectionExperimentConfig.from_json(out_json)
                self.assertEqual(loaded.as_dict(), reloaded.as_dict())

        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="x", audio_feature_type="bad"
            )
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(model_type="bad_arch")
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(mert_dim=0)
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(ddcl_mert_hidden_dim=0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(lr_schedule="invalid")

    def test_prophetnet_curriculum_weights_and_loss(self):
        w_start = losses.prophetnet_horizon_weights(0, 100, 4)
        w_mid = losses.prophetnet_horizon_weights(50, 100, 4)
        w_end = losses.prophetnet_horizon_weights(100, 100, 4)
        self.assertEqual(w_start, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(w_end, [1.0, 1.0, 1.0, 1.0])
        self.assertGreater(w_mid[1], w_mid[2])
        self.assertGreater(w_mid[2], w_mid[3])

        logits = torch.randn(2, 8, constants.N_ARROW_CLASSES, requires_grad=True)
        fut = [torch.randn(2, 8, constants.N_ARROW_CLASSES) for _ in range(3)]
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))
        targets[:, -2:] = -100
        vq = torch.tensor(0.25)
        total, step0 = losses.compute_selection_loss(
            logits,
            targets,
            future_logits=fut,
            horizon_weights=w_mid,
            vq_loss=vq,
        )
        self.assertGreater(float(total.item()), float(step0.item()))
        total.backward()
        self.assertIsNotNone(logits.grad)


class SelectionModelsAndPipelineTest(unittest.TestCase):
    def test_ddc_train_eval_grounding_and_freerun_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(root, with_mel=False)
            out_dir = root / "out_ddc"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=16,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=32,
                    lstm_layers=2,
                    dropout_rate=0.1,
                ),
                run=config.SelectionRunConfig(
                    epoch=2,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    use_ema=True,
                    lr_schedule="cosine",
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertIn("best_val_acc", summary)
            self.assertTrue((out_dir / "best.pt").is_file())
            self.assertTrue((out_dir / "best_acc.pt").is_file())
            self.assertTrue((out_dir / "last.pt").is_file())

            # Reload via CLI eval + free-run validity check
            eval_json = root / "eval.json"
            rc = selection_eval.main(
                [
                    "--checkpoint",
                    str(out_dir / "best.pt"),
                    "--split",
                    "val",
                    "--device",
                    "cpu",
                    "--diagnose_grounding",
                    "--diagnose_freerun",
                    "--freerun_greedy",
                    "--output_json",
                    str(eval_json),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(eval_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["freerun_constrained"]["hard_validity"], 1.0)
            self.assertEqual(rep["freerun_constrained"]["n_violations"], 0.0)
            # No-audio DDC must have 0.0 grounding delta
            self.assertEqual(rep["grounding"]["deltas"]["top1_drop_shuffle"], 0.0)

    def test_ddcl_convlstm_and_cnn_and_mert_forward_train_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            for audio_type, use_cnn in (("mel", False), ("mel", True), ("mert", False)):
                out_dir = root / f"out_ddcl_{audio_type}_{int(use_cnn)}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(index_path),
                        data_root=str(root),
                        audio_feature_type=audio_type,
                        audio_radius=7,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=32,
                        lstm_layers=2,
                        convlstm_filters=(4, 8),
                        fc_dims=(64, 32),
                        use_cnn_audio=use_cnn,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                    ),
                )
                trainers.train_selection(exp, device="cpu", precision="fp32")
                model, loaded_exp, _extra = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                val_charts = datasets.load_selection_split(
                    loaded_exp.dataset, split="val"
                )
                g_rep = evaluation.diagnose_selection_grounding(
                    model, val_charts, loaded_exp, device=torch.device("cpu")
                )
                self.assertIn("top1_drop_shuffle", g_rep["deltas"])
                fr = evaluation.evaluate_freerun_charts(
                    model,
                    val_charts,
                    loaded_exp,
                    device=torch.device("cpu"),
                    greedy=True,
                    enforce_validity=True,
                )
                self.assertEqual(fr["hard_validity"], 1.0)

    def test_itgpt_transformer_rvq_small_and_mert_train_and_sliding_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            for audio_type, use_small in (
                ("mel", False),
                ("mel", True),
                ("mert", False),
            ):
                out_dir = root / f"out_itgpt_{audio_type}_{int(use_small)}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(index_path),
                        data_root=str(root),
                        audio_feature_type=audio_type,
                        audio_radius=10,
                        context_len=12,  # < 24 steps so sliding-window eval is exercised!
                        batch_size=2,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=64,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        cnn_hidden=8,
                        dropout_rate=0.1,
                        use_rvq=True,
                        rvq_num_quantizers=2,
                        rvq_codebook_size=16,
                        use_small_audio_encoder=use_small,
                        prophetnet_horizons=4,
                        history_dropout_max=0.2,
                        history_dropout_warmup_steps=2,
                        mert_dim=_SMALL_MERT_DIM,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                    ),
                )
                cfg_path = root / f"cfg_{audio_type}_{int(use_small)}.json"
                exp.to_json(cfg_path)
                rc = selection_train.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--precision",
                        "fp32",
                    ]
                )
                self.assertEqual(rc, 0)
                model, loaded_exp, _extra = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                val_charts = datasets.load_selection_split(
                    loaded_exp.dataset, split="val"
                )
                # Exercise sliding-window eval (> context_len=12) and nucleus+rep-penalty freerun.
                rep = evaluation.evaluate_selection_charts(
                    model, val_charts, loaded_exp, device=torch.device("cpu")
                )
                self.assertEqual(rep["micro"]["n_steps"], 24)
                fr = evaluation.evaluate_freerun_charts(
                    model,
                    val_charts,
                    loaded_exp,
                    device=torch.device("cpu"),
                    greedy=False,
                    temperature=1.0,
                    top_p=0.9,
                    enforce_validity=True,
                    repetition_penalty_base=1.07,
                )
                self.assertEqual(fr["hard_validity"], 1.0)
                self.assertEqual(fr["n_violations"], 0.0)

    def test_dataset_config_audio_aux_indices(self):
        ds0 = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_beat_phase=False,
            use_hold_state_input=False,
            use_difficulty_input=False,
        )
        self.assertIsNone(ds0.hold_state_slice)
        self.assertEqual(ds0.audio_aux_indices, (0, 1))

        ds1 = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_beat_phase=False,
            use_hold_state_input=True,
            use_difficulty_input=False,
        )
        self.assertEqual(ds1.hold_state_slice, (2, 6))
        self.assertEqual(ds1.audio_aux_indices, (0, 1))

        ds2 = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_difficulty_input=True,
        )
        self.assertEqual(ds2.hold_state_slice, (3, 7))
        self.assertEqual(ds2.audio_aux_indices, (0, 1, 2, 7, 8))

    def test_itgpt_aligned_fusion_hold_state_causality_and_prefix_parity(self):
        torch.manual_seed(0)
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            audio_radius=3,
            context_len=16,
            use_beat_phase=False,
            use_hold_state_input=True,
            use_difficulty_input=False,
        )
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=64,
            n_heads=4,
            n_audio_layers=1,
            n_pre_cross_layers=2,
            n_cross_layers=1,
            n_post_cross_layers=2,
            dropout_rate=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            prophetnet_horizons=4,
        )
        exp = config.SelectionExperimentConfig(
            dataset=ds, model=mc, run=config.SelectionRunConfig()
        )
        model = models.build_selection_model(exp)
        assert isinstance(model, models.ItgptSelectionModel)
        model.eval()

        seq_len = 10
        prev_tokens = torch.randint(0, 64, (2, seq_len))
        aux_a = torch.zeros((2, seq_len, ds.aux_dim), dtype=torch.float32)
        aux_a[..., 0] = 0.5
        aux_a[..., 1] = 0.5
        aux_a[:, 3, 2:6] = 1.0  # hold state at step 3
        step_audio = torch.randn((2, seq_len, 2 * ds.audio_radius + 1, 1024))

        # Mutate hold states strictly AFTER step 4 (steps 5..9): must NOT leak to <=4!
        aux_b = aux_a.clone()
        aux_b[:, 5:, 2:6] = 1.0 - aux_b[:, 5:, 2:6]
        prev_b = prev_tokens.clone()
        prev_b[:, 5:] = (prev_b[:, 5:] + 7) % 64

        with torch.no_grad():
            ctx_a, _ = model.encode_audio_context(step_audio, aux_a)
            ctx_b, _ = model.encode_audio_context(step_audio, aux_b)
            # Bidirectional audio context must be 100% invariant to hold-state columns.
            self.assertTrue(torch.allclose(ctx_a, ctx_b, atol=1e-6))

            out_a = model(
                prev_tokens, aux_a, step_audio=step_audio, return_future=False
            )
            out_b = model(prev_b, aux_b, step_audio=step_audio, return_future=False)
            self.assertTrue(
                torch.allclose(
                    out_a["logits"][:, :5], out_b["logits"][:, :5], atol=1e-5
                )
            )

            # Prefix decoding with pre-encoded full audio_ctx must match full forward!
            out_prefix = model(
                prev_tokens[:, :5],
                aux_a[:, :5],
                audio_ctx=ctx_a,
                return_future=False,
            )
            self.assertTrue(
                torch.allclose(out_prefix["logits"], out_a["logits"][:, :5], atol=1e-5)
            )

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

    def test_density_and_panel_recency_mirror_causality_and_freerun_parity(self):
        codes = np.array(
            [
                _arrow_code("1000"),  # beat 0: panel 0 tap
                _arrow_code("0200"),  # beat 1: panel 1 hold start
                _arrow_code("0000"),  # beat 2: empty (panel 1 still holding)
                _arrow_code("0300"),  # beat 4: panel 1 release (not a press!)
                _arrow_code("1000"),  # beat 20: >16 beats since beat 0 -> saturated 1.0
            ],
            dtype=np.int64,
        )
        beats = np.array([0.0, 1.0, 2.0, 4.0, 20.0], dtype=np.float64)
        rec = hold_state.compute_causal_panel_recency(codes, beats)
        denom = np.log1p(16.0)
        # Step 0: all panels never active -> 1.0 saturated
        np.testing.assert_allclose(rec[0], [1.0, 1.0, 1.0, 1.0], atol=1e-6)
        # Step 1 (beat 1): panel 0 active at beat 0 (dt=1.0), others never active
        np.testing.assert_allclose(
            rec[1], [np.log1p(1.0) / denom, 1.0, 1.0, 1.0], atol=1e-6
        )
        # Step 2 (beat 2): panel 0 dt=2.0, panel 1 dt=1.0
        np.testing.assert_allclose(
            rec[2],
            [np.log1p(2.0) / denom, np.log1p(1.0) / denom, 1.0, 1.0],
            atol=1e-6,
        )
        # Step 3 (beat 4): panel 0 dt=4.0, panel 1 dt=3.0 (release at step 3 doesn't affect step 3)
        np.testing.assert_allclose(
            rec[3],
            [np.log1p(4.0) / denom, np.log1p(3.0) / denom, 1.0, 1.0],
            atol=1e-6,
        )
        # Step 4 (beat 20): panel 0 dt=20->clipped 16 (1.0), panel 1 dt=19->1.0 (release did NOT reset)
        np.testing.assert_allclose(rec[4], [1.0, 1.0, 1.0, 1.0], atol=1e-6)

        # 4-way mirror equivariance
        for mode in constants.MIRROR_MODES:
            mirrored_codes = hold_state.mirror_arrow_codes(codes, mode)
            rec_from_mirrored = hold_state.compute_causal_panel_recency(
                mirrored_codes, beats
            )
            rec_permuted = hold_state.mirror_panel_features(rec, mode)
            np.testing.assert_allclose(rec_from_mirrored, rec_permuted, atol=1e-6)

        # Config slices, audio_aux_indices exclusion, density clamping, and JSON roundtrip
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
        )
        self.assertEqual(ds.aux_dim, 14)
        self.assertEqual(ds.hold_state_slice, (3, 7))
        self.assertEqual(ds.panel_recency_slice, (7, 11))
        self.assertEqual(ds.audio_aux_indices, (0, 1, 2, 11, 12, 13))

        chart = datasets.SelectionChart(
            song_key="pack/test",
            difficulty="hard",
            meter=10,
            bpm=150.0,
            density=12.0,  # > 8.0 -> clamps to 1.0
            times_sec=beats * 0.5,
            beats=beats,
            arrow_codes=codes,
            delta_beat_prev=np.zeros(5, dtype=np.float32),
            delta_beat_next=np.zeros(5, dtype=np.float32),
            beat_phase=np.zeros(5, dtype=np.float32),
            hold_states=hold_state.compute_causal_hold_states(codes),
            audio_path="",
            panel_recency=rec,
        )
        aux_m1 = datasets.build_aux_features(chart, ds, mirror_mode=1)
        self.assertEqual(aux_m1.shape, (5, 14))
        np.testing.assert_allclose(aux_m1[:, -1], 1.0, atol=1e-6)
        np.testing.assert_allclose(
            aux_m1[:, 7:11],
            hold_state.mirror_panel_features(rec, 1),
            atol=1e-6,
        )

        # Free-run parity: capture aux rows fed to a recording model during
        # generate_chart_autoregressive and verify exact match with causal
        # hold_states & panel_recency computed on the generated codes.
        class _RecordingItgpt(torch.nn.Module):
            def __init__(self, base: models.ItgptSelectionModel) -> None:
                super().__init__()
                self.base = base
                self.seen_last_aux: list[np.ndarray] = []

            def forward(self, prev_tokens, aux, **kwargs):
                self.seen_last_aux.append(aux[0, -1].detach().cpu().numpy().copy())
                return self.base(prev_tokens, aux, **kwargs)

        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
                context_len=16,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=64,
                n_heads=4,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
            ),
            run=config.SelectionRunConfig(),
        )
        base_m = models.build_selection_model(exp)
        rec_m = _RecordingItgpt(base_m)
        gen_codes = evaluation.generate_chart_autoregressive(
            rec_m,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=True,
            enforce_validity=True,
        )
        expected_hold = hold_state.compute_causal_hold_states(gen_codes)
        expected_rec = hold_state.compute_causal_panel_recency(gen_codes, chart.beats)
        observed_aux = np.stack(rec_m.seen_last_aux, axis=0)
        np.testing.assert_allclose(observed_aux[:, 3:7], expected_hold, atol=1e-6)
        np.testing.assert_allclose(observed_aux[:, 7:11], expected_rec, atol=1e-6)

    def test_itgpt_panel_recency_strict_causality_and_audio_exclusion(self):
        torch.manual_seed(11)
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            audio_radius=3,
            context_len=16,
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
        )
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=64,
            n_heads=4,
            n_audio_layers=1,
            n_pre_cross_layers=2,
            n_cross_layers=1,
            n_post_cross_layers=2,
            dropout_rate=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
        )
        exp = config.SelectionExperimentConfig(
            dataset=ds, model=mc, run=config.SelectionRunConfig()
        )
        model = models.build_selection_model(exp)
        assert isinstance(model, models.ItgptSelectionModel)
        model.eval()

        n = 10
        beats = np.arange(n, dtype=np.float64) * 0.5
        codes_a = np.array(
            [_arrow_code(r) for r in ("1000", "0200", "0010", "0300", "0001") * 2],
            dtype=np.int64,
        )
        # Mutate arrow_codes[t:] starting at t = 5 (steps 5..9).
        codes_b = codes_a.copy()
        codes_b[5:] = np.array(
            [_arrow_code(r) for r in ("0001", "2000", "0100", "3000", "0010")],
            dtype=np.int64,
        )

        def _make_chart(codes_arr: np.ndarray) -> datasets.SelectionChart:
            return datasets.SelectionChart(
                song_key="pack/causal",
                difficulty="hard",
                meter=9,
                bpm=140.0,
                density=4.0,
                times_sec=beats * 0.4,
                beats=beats,
                arrow_codes=codes_arr,
                delta_beat_prev=np.full(n, 0.5, dtype=np.float32),
                delta_beat_next=np.full(n, 0.5, dtype=np.float32),
                beat_phase=np.mod(beats, 1.0).astype(np.float32),
                hold_states=hold_state.compute_causal_hold_states(codes_arr),
                audio_path="",
                panel_recency=hold_state.compute_causal_panel_recency(codes_arr, beats),
            )

        def _to_tensors(
            chart: datasets.SelectionChart,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            prev_seq = np.empty((n,), dtype=np.int64)
            prev_seq[0] = constants.START_TOKEN_ID
            prev_seq[1:] = chart.arrow_codes[:-1]
            aux_seq = datasets.build_aux_features(chart, ds, mirror_mode=0)
            return (
                torch.from_numpy(prev_seq[np.newaxis, :]),
                torch.from_numpy(aux_seq[np.newaxis, :, :]),
            )

        prev_a, aux_a = _to_tensors(_make_chart(codes_a))
        prev_b, aux_b = _to_tensors(_make_chart(codes_b))
        step_audio = torch.randn((1, n, 2 * ds.audio_radius + 1, constants.MERT_DIM))

        with torch.no_grad():
            ctx_a, _ = model.encode_audio_context(step_audio, aux_a)
            ctx_b, _ = model.encode_audio_context(step_audio, aux_b)
            # Bidirectional audio context must be 100% invariant to hold + recency.
            self.assertTrue(torch.allclose(ctx_a, ctx_b, atol=1e-6))

            out_a = model(prev_a, aux_a, step_audio=step_audio, return_future=False)
            out_b = model(prev_b, aux_b, step_audio=step_audio, return_future=False)
            # Predictions at steps <= 5 (indices 0..5) cannot see codes[5:].
            self.assertTrue(
                torch.allclose(
                    out_a["logits"][:, :6], out_b["logits"][:, :6], atol=1e-6
                )
            )

    def test_init_weights_cli_exact_and_partial_transfer(self):
        parser = selection_train._build_parser()
        parsed = parser.parse_args(
            ["--config", "c.json", "--init_weights", "models/pre.pt"]
        )
        self.assertEqual(parsed.init_weights, "models/pre.pt")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(root, with_mel=False)
            pre_dir = root / "pre"
            pre_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=16,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=False,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=64,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.1,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(pre_dir),
                ),
            )
            trainers.train_selection(pre_exp, device="cpu", precision="fp32")
            pre_ckpt = pre_dir / "best.pt"
            pre_model, _, _ = models.load_selection_checkpoint(pre_ckpt, device="cpu")

            # Exact transfer loading via CLI --init_weights
            exact_dir = root / "exact_ft"
            exact_cfg_path = root / "exact_ft.json"
            exact_exp = config.SelectionExperimentConfig.from_dict(pre_exp.as_dict())
            exact_exp.run.model_output_dir = str(exact_dir)
            exact_exp.run.epoch = 1
            exact_exp.to_json(exact_cfg_path)
            rc = selection_train.main(
                [
                    "--config",
                    str(exact_cfg_path),
                    "--init_weights",
                    str(pre_ckpt),
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((exact_dir / "best.pt").is_file())

            # Partial transfer loading when aux_dim changes (adding hold + recency + density)
            part_dir = root / "partial_ft"
            part_exp = config.SelectionExperimentConfig.from_dict(pre_exp.as_dict())
            part_exp.dataset = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                audio_feature_type="none",
                context_len=16,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_density_input=True,
            )
            part_exp.run.model_output_dir = str(part_dir)
            part_exp.run.use_ema = True
            part_exp.run.init_weights_path = str(pre_ckpt)

            # Verify _load_init_weights copies matching tensors while skipping extra_proj shape mismatch
            target_m = models.build_selection_model(part_exp)
            trainers._load_init_weights(target_m, str(pre_ckpt))
            self.assertTrue(
                torch.equal(
                    target_m.state_dict()["step_emb.weight"],
                    pre_model.state_dict()["step_emb.weight"],
                )
            )
            self.assertEqual(
                target_m.state_dict()["step_aux_enc.extra_proj.weight"].shape,
                (32, part_exp.dataset.aux_dim - 2),
            )
            trainers.train_selection(part_exp, device="cpu", precision="fp32")
            self.assertTrue((part_dir / "best.pt").is_file())

            with self.assertRaises(FileNotFoundError):
                trainers._load_init_weights(target_m, str(root / "missing.pt"))

    def test_ddcl_future_rhythm_lookahead_causality_and_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=False
            )
            for audio_type in ("none", "mel"):
                out_dir = root / f"out_ddcl_fr_{audio_type}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(index_path),
                        data_root=str(root),
                        audio_feature_type=audio_type,
                        audio_radius=7,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=32,
                        lstm_layers=2,
                        convlstm_filters=(4, 8),
                        fc_dims=(64, 32),
                        use_ddcl_future_rhythm=True,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                    ),
                )
                # Config roundtrip preserves use_ddcl_future_rhythm
                self.assertEqual(
                    config.SelectionExperimentConfig.from_dict(exp.as_dict()).as_dict(),
                    exp.as_dict(),
                )
                trainers.train_selection(exp, device="cpu", precision="fp32")
                model, loaded_exp, _ = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                self.assertTrue(loaded_exp.model.use_ddcl_future_rhythm)
                val_charts = datasets.load_selection_split(
                    loaded_exp.dataset, split="val"
                )
                rng = np.random.default_rng(1)
                batch = datasets.sample_ddcl_batch(
                    val_charts,
                    loaded_exp.dataset,
                    rng,
                    batch_size=3,
                    include_future_rhythm=True,
                )
                self.assertIn("future_rhythm", batch)
                self.assertEqual(batch["future_rhythm"].shape, (3, 4, 3))

                # Mutating future arrow_codes[t:] must NOT change future_rhythm or step t logits
                chart = val_charts[0]
                t_check = 6
                ex_orig = datasets.build_ddcl_step_examples(
                    chart,
                    np.array([t_check], dtype=np.int64),
                    loaded_exp.dataset,
                    include_future_rhythm=True,
                )
                mutated_codes = chart.arrow_codes.copy()
                mutated_codes[t_check:] = _arrow_code("1111")
                chart_mut = dataclasses.replace(
                    chart,
                    arrow_codes=mutated_codes,
                    hold_states=hold_state.compute_causal_hold_states(mutated_codes),
                )
                ex_mut = datasets.build_ddcl_step_examples(
                    chart_mut,
                    np.array([t_check], dtype=np.int64),
                    loaded_exp.dataset,
                    include_future_rhythm=True,
                )
                np.testing.assert_allclose(
                    ex_orig["future_rhythm"], ex_mut["future_rhythm"], atol=1e-6
                )
                model.eval()
                with torch.no_grad():
                    kw_a = {"future_rhythm": torch.from_numpy(ex_orig["future_rhythm"])}
                    kw_b = {"future_rhythm": torch.from_numpy(ex_mut["future_rhythm"])}
                    if "past_audio" in ex_orig:
                        kw_a["past_audio"] = torch.from_numpy(ex_orig["past_audio"])
                        kw_a["future_audio"] = torch.from_numpy(ex_orig["future_audio"])
                        kw_b["past_audio"] = torch.from_numpy(ex_mut["past_audio"])
                        kw_b["future_audio"] = torch.from_numpy(ex_mut["future_audio"])
                    logits_a = model(
                        torch.from_numpy(ex_orig["prev_tokens"]),
                        torch.from_numpy(ex_orig["aux"]),
                        **kw_a,
                    )["logits"]
                    logits_b = model(
                        torch.from_numpy(ex_mut["prev_tokens"]),
                        torch.from_numpy(ex_mut["aux"]),
                        **kw_b,
                    )["logits"]
                    self.assertTrue(torch.allclose(logits_a, logits_b, atol=1e-6))

                rep = evaluation.evaluate_selection_charts(
                    model, val_charts, loaded_exp, device=torch.device("cpu")
                )
                self.assertEqual(rep["micro"]["n_steps"], 24)
                fr = evaluation.evaluate_freerun_charts(
                    model,
                    val_charts,
                    loaded_exp,
                    device=torch.device("cpu"),
                    greedy=True,
                    enforce_validity=True,
                )
                self.assertEqual(fr["hard_validity"], 1.0)

    def test_itgpt_mert_attack_sustain_and_no_abs_pos(self):
        torch.manual_seed(7)
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            audio_radius=4,
            context_len=16,
        )
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=64,
            n_heads=4,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            dropout_rate=0.0,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
        )
        exp = config.SelectionExperimentConfig(
            dataset=ds, model=mc, run=config.SelectionRunConfig()
        )
        model = models.build_selection_model(exp)
        assert isinstance(model, models.ItgptSelectionModel)
        model.eval()
        self.assertIsNone(model.step_pos)
        self.assertIsNone(model.audio_pos)
        assert model.audio_encoder is not None
        self.assertTrue(model.audio_encoder.use_mert_attack_sustain)

        # Attack vs sustain asymmetry: swapping pre-onset vs post-onset frames changes output
        win = 2 * ds.audio_radius + 1
        mert_a = torch.zeros((1, 4, win, constants.MERT_DIM))
        mert_a[:, :, : ds.audio_radius, :] = 1.0
        mert_b = torch.zeros((1, 4, win, constants.MERT_DIM))
        mert_b[:, :, ds.audio_radius + 1 :, :] = 1.0
        with torch.no_grad():
            enc_a, vq_a = model.audio_encoder(mert_a)
            enc_b, _ = model.audio_encoder(mert_b)
            self.assertEqual(enc_a.shape, (1, 4, 64))
            self.assertEqual(float(vq_a.item()), 0.0)
            self.assertFalse(torch.allclose(enc_a, enc_b, atol=1e-4))

        # Train + reload checkpoint roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True
            )
            out_dir = root / "itgpt_mert_as_noabs"
            exp.dataset = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=4,
                context_len=16,
                batch_size=2,
            )
            exp.run = config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=1,
                eval_every_epochs=1,
                mixed_precision=False,
                model_output_dir=str(out_dir),
            )
            trainers.train_selection(exp, device="cpu", precision="fp32")
            reloaded, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            assert isinstance(reloaded, models.ItgptSelectionModel)
            self.assertIsNone(reloaded.step_pos)
            self.assertIsNone(reloaded.audio_pos)
            self.assertTrue(loaded_exp.model.use_mert_attack_sustain)
            self.assertFalse(loaded_exp.model.use_abs_pos)

    def test_rdrop_kl_loss_and_training(self):
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(rdrop_kl_weight=-0.1)

        logits1 = torch.randn(2, 6, constants.N_ARROW_CLASSES, requires_grad=True)
        logits2 = torch.randn(2, 6, constants.N_ARROW_CLASSES, requires_grad=True)
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 6))
        targets[:, -2:] = -100

        # Identical logits -> 0 KL
        kl_zero = losses.selection_rdrop_kl(logits1, logits1.detach(), targets)
        self.assertAlmostEqual(float(kl_zero.item()), 0.0, places=6)

        # Symmetric & positive
        kl_ab = losses.selection_rdrop_kl(logits1, logits2, targets)
        kl_ba = losses.selection_rdrop_kl(logits2, logits1, targets)
        self.assertGreater(float(kl_ab.item()), 0.0)
        self.assertAlmostEqual(float(kl_ab.item()), float(kl_ba.item()), places=5)

        # Masked positions (-100) must not affect KL or receive gradient
        logits2_masked = logits2.detach().clone()
        logits2_masked[:, -2:, :] += 50.0
        kl_masked = losses.selection_rdrop_kl(logits1, logits2_masked, targets)
        self.assertAlmostEqual(float(kl_ab.item()), float(kl_masked.item()), places=5)
        kl_ab.backward()
        assert logits1.grad is not None
        self.assertEqual(float(logits1.grad[:, -2:, :].abs().max().item()), 0.0)

        # All-ignored targets -> clean 0 without NaN
        all_ignored = torch.full((2, 6), -100, dtype=torch.long)
        kl_empty = losses.selection_rdrop_kl(logits1, logits2, all_ignored)
        self.assertEqual(float(kl_empty.item()), 0.0)

        # End-to-end training with rdrop_kl_weight > 0.0
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(root, with_mel=False)
            out_dir = root / "itgpt_rdrop"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=16,
                    batch_size=2,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=64,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    rdrop_kl_weight=1.0,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((out_dir / "best.pt").is_file())

    def test_panel_marginal_aux_loss_and_training(self):
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(panel_aux_loss_weight=-0.1)

        # Uniform logits -> marginal CE per panel equals log(4)
        uniform_logits = torch.zeros(2, 5, constants.N_ARROW_CLASSES)
        targets = torch.tensor(
            [
                [
                    _arrow_code("1000"),
                    _arrow_code("0200"),
                    _arrow_code("1100"),
                    -100,
                    -100,
                ],
                [_arrow_code("0030"), _arrow_code("0001"), -100, -100, -100],
            ],
            dtype=torch.long,
        )
        loss_u = losses.selection_panel_marginal_ce(uniform_logits, targets)
        self.assertAlmostEqual(float(loss_u.item()), float(np.log(4.0)), places=5)

        # Peaked logits on exact target class -> marginal CE approaches 0 and
        # masked positions (-100) receive zero gradient
        peaked_logits = torch.zeros(2, 5, constants.N_ARROW_CLASSES, requires_grad=True)
        with torch.no_grad():
            bias = torch.zeros(2, 5, constants.N_ARROW_CLASSES)
            for b in range(2):
                for t in range(5):
                    code = int(targets[b, t].item())
                    if code >= 0:
                        bias[b, t, code] = 20.0
                    else:
                        bias[b, t, 0] = 20.0
        logits_in = (peaked_logits + bias).requires_grad_(True)
        logits_in.retain_grad()
        loss_p = losses.selection_panel_marginal_ce(logits_in, targets)
        self.assertLess(float(loss_p.item()), 1e-4)
        loss_p.backward()
        assert logits_in.grad is not None
        self.assertEqual(float(logits_in.grad[targets == -100].abs().max().item()), 0.0)

        # All-ignored targets -> clean 0 without NaN
        all_ignored = torch.full((2, 5), -100, dtype=torch.long)
        loss_empty = losses.selection_panel_marginal_ce(uniform_logits, all_ignored)
        self.assertEqual(float(loss_empty.item()), 0.0)

        # End-to-end training with panel_aux_loss_weight > 0.0 and R-Drop together
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(root, with_mel=False)
            out_dir = root / "itgpt_panel_aux"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=16,
                    batch_size=2,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=64,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.1,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    rdrop_kl_weight=0.5,
                    panel_aux_loss_weight=0.2,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((out_dir / "best.pt").is_file())

    def test_eval_selection_ensemble_heterogeneous_ddcl_and_itgpt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ddcl_dir = root / "ens_ddcl"
            ddcl_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="mel",
                    audio_radius=7,
                    context_len=16,
                    ddcl_audio_steps=4,
                    batch_size=4,
                    use_hold_state_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(32, 16),
                    use_ddcl_future_rhythm=True,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(ddcl_dir),
                ),
            )
            ddcl_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(11)
            models.save_selection_checkpoint(
                models.build_selection_model(ddcl_exp), ddcl_exp, ddcl_dir / "best.pt"
            )

            itgpt_dir = root / "ens_itgpt"
            itgpt_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=4,
                    context_len=16,
                    batch_size=2,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_density_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    use_mert_attack_sustain=True,
                    use_abs_pos=False,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(itgpt_dir),
                ),
            )
            itgpt_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(12)
            models.save_selection_checkpoint(
                models.build_selection_model(itgpt_exp),
                itgpt_exp,
                itgpt_dir / "best.pt",
            )

            out_probs = root / "ens_probs.json"
            rc_probs = eval_selection_ensemble.main(
                [
                    "--checkpoints",
                    str(ddcl_dir / "best.pt"),
                    str(itgpt_dir / "best.pt"),
                    "--weights",
                    "0.4",
                    "0.6",
                    "--blend_mode",
                    "probs",
                    "--split",
                    "val",
                    "--device",
                    "cpu",
                    "--freerun_greedy",
                    "--output_json",
                    str(out_probs),
                ]
            )
            self.assertEqual(rc_probs, 0)
            rep = json.loads(out_probs.read_text(encoding="utf-8"))
            self.assertEqual(
                rep["model_types"],
                [constants.MODEL_TYPE_DDCL, constants.MODEL_TYPE_ITGPT],
            )
            self.assertEqual(rep["eval"]["micro"]["n_steps"], 24)
            self.assertEqual(rep["freerun_constrained"]["hard_validity"], 1.0)
            self.assertEqual(rep["freerun_constrained"]["n_violations"], 0.0)
            self.assertIn("playability", rep["freerun_constrained"])
            self.assertIn(
                "pred_doublestep_rate", rep["freerun_constrained"]["playability"]
            )
            self.assertIn("hold_durations", rep["freerun_constrained"]["playability"])

            rep_logits = eval_selection_ensemble.evaluate_selection_ensemble(
                [ddcl_dir / "best.pt", itgpt_dir / "best.pt"],
                blend_mode="logits",
                split="val",
                device="cpu",
                include_freerun=False,
            )
            self.assertEqual(rep_logits["blend_mode"], "logits")
            self.assertNotIn("freerun_constrained", rep_logits)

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

    def test_itgpt_padded_eval_window_matches_unpadded_logits(self) -> None:
        """Right-padding an ITGPT eval window to static ctx preserves valid logits."""
        torch.manual_seed(7)
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="unused.json",
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                use_beat_phase=True,
                use_hold_state_input=True,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=32,
                n_heads=4,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                audio_dropout=0.0,
                use_aligned_audio_fusion=True,
                use_factored_step_input=True,
                use_mert_attack_sustain=False,
                use_abs_pos=False,
            ),
            run=config.SelectionRunConfig(),
        )
        model = models.build_selection_model(exp)
        model.eval()
        win_len = 7
        prev = np.array([constants.START_TOKEN_ID, 1, 2, 4, 8, 3, 12], dtype=np.int64)
        aux = (
            np.random.default_rng(11)
            .normal(size=(win_len, exp.dataset.aux_dim))
            .astype(np.float32)
        )
        aud = (
            np.random.default_rng(12)
            .normal(
                size=(win_len, 2 * exp.dataset.audio_radius + 1, constants.MERT_DIM)
            )
            .astype(np.float32)
        )

        with torch.no_grad():
            unpadded = evaluation._run_itgpt_window(
                model,
                prev,
                aux,
                aud,
                ctx=16,
                device=torch.device("cpu"),
                pad_to_ctx=False,
                amp_dtype=None,
            )
            padded = evaluation._run_itgpt_window(
                model,
                prev,
                aux,
                aud,
                ctx=16,
                device=torch.device("cpu"),
                pad_to_ctx=True,
                amp_dtype=None,
            )
        self.assertEqual(unpadded.shape, (win_len, constants.N_ARROW_CLASSES))
        self.assertEqual(padded.shape, (win_len, constants.N_ARROW_CLASSES))
        np.testing.assert_allclose(padded, unpadded, atol=1e-4, rtol=1e-4)

    def test_tpu_explicit_attention_and_static_losses_match_standard_paths(self):
        """TPU explicit attention matches SDPA and masked static losses handle all-ignore."""
        from unittest import mock  # noqa: PLC0415

        from torch.nn import functional as nn_func  # noqa: PLC0415

        torch.manual_seed(13)
        q = torch.randn((2, 4, 12, 16))
        k = torch.randn((2, 4, 12, 16))
        v = torch.randn((2, 4, 12, 16))
        bias = torch.randn((1, 4, 12, 12))
        ref = nn_func.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=0.0, is_causal=False
        )
        with mock.patch(
            "stepcovnet.selection.models.runtime.is_tpu_device", return_value=True
        ):
            tpu_out = models._tpu_or_sdpa_attention(
                q, k, v, attn_mask=bias, dropout_p=0.0, training=False
            )
        torch.testing.assert_close(tpu_out, ref, atol=1e-5, rtol=1e-5)

        logits_a = torch.randn((2, 5, constants.N_ARROW_CLASSES), requires_grad=True)
        logits_b = torch.randn((2, 5, constants.N_ARROW_CLASSES), requires_grad=True)
        all_ignored = torch.full((2, 5), -100, dtype=torch.long)
        ce_ign = losses.selection_cross_entropy(logits_a, all_ignored)
        kl_ign = losses.selection_rdrop_kl(logits_a, logits_b, all_ignored)
        paux_ign = losses.selection_panel_marginal_ce(logits_a, all_ignored)
        self.assertEqual(float(ce_ign.item()), 0.0)
        self.assertEqual(float(kl_ign.item()), 0.0)
        self.assertEqual(float(paux_ign.item()), 0.0)
        (ce_ign + kl_ign + paux_ign).backward()
        assert logits_a.grad is not None
        self.assertTrue(torch.isfinite(logits_a.grad).all())

    def test_tpu_eval_static_shapes_itgpt_mask_and_ddcl_tail_pad(self) -> None:
        """TPU eval always passes fixed valid_mask for ITGPT and pads DDCL tail batches."""
        import contextlib  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415

        torch.manual_seed(21)
        exp_itgpt = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="unused.json",
                audio_feature_type="none",
                context_len=8,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=32,
                n_heads=4,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                audio_dropout=0.0,
                use_abs_pos=False,
            ),
            run=config.SelectionRunConfig(),
        )
        base_itgpt = models.build_selection_model(exp_itgpt)
        base_itgpt.eval()
        seen_masks: list[tuple[torch.Tensor | None, tuple[int, ...]]] = []

        class _MaskSpy(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, prev_tokens, aux, valid_mask=None, **kwargs):
                seen_masks.append((valid_mask, tuple(prev_tokens.shape)))
                return self.inner(prev_tokens, aux, valid_mask=valid_mask, **kwargs)

        spy = _MaskSpy(base_itgpt)
        spy.eval()
        for win_len in (5, 8):
            prev = np.full((win_len,), constants.START_TOKEN_ID, dtype=np.int64)
            aux = np.zeros((win_len, exp_itgpt.dataset.aux_dim), dtype=np.float32)
            with torch.no_grad():
                evaluation._run_itgpt_window(
                    spy,
                    prev,
                    aux,
                    None,
                    ctx=8,
                    device=torch.device("cpu"),
                    pad_to_ctx=True,
                    amp_dtype=None,
                )
        self.assertEqual(len(seen_masks), 2)
        mask_short, shape_short = seen_masks[0]
        mask_full, shape_full = seen_masks[1]
        assert mask_short is not None and mask_full is not None
        self.assertEqual(shape_short, (1, 8))
        self.assertEqual(shape_full, (1, 8))
        self.assertEqual(tuple(mask_short.shape), (1, 8))
        self.assertEqual(tuple(mask_full.shape), (1, 8))
        self.assertTrue(
            bool(mask_short[0, :5].all()) and not bool(mask_short[0, 5:].any())
        )
        self.assertTrue(bool(mask_full.all()))

        exp_ddcl = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="unused.json",
                audio_feature_type="none",
                context_len=8,
                ddcl_audio_steps=4,
                use_beat_phase=True,
                use_hold_state_input=True,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                convlstm_filters=(4, 8),
                fc_dims=(32, 16),
                fc_dropout=0.0,
                lstm_dropout=0.0,
                use_ddcl_future_rhythm=True,
            ),
            run=config.SelectionRunConfig(),
        )
        ddcl_base = models.build_selection_model(exp_ddcl)
        ddcl_base.eval()
        codes = np.array([1, 2, 4, 8, 1, 2, 4, 8, 3, 12], dtype=np.int64)
        beats = np.arange(codes.size, dtype=np.float64) * 0.5
        chart = datasets.SelectionChart(
            song_key="pack/ddcl_tpu_pad",
            difficulty="challenge",
            meter=10,
            bpm=120.0,
            density=2.0,
            times_sec=beats * 0.5,
            beats=beats,
            arrow_codes=codes,
            delta_beat_prev=np.ones(codes.size, dtype=np.float32) * 0.5,
            delta_beat_next=np.ones(codes.size, dtype=np.float32) * 0.5,
            beat_phase=np.zeros(codes.size, dtype=np.float32),
            hold_states=hold_state.compute_causal_hold_states(codes),
            audio_path="",
        )
        ref_logits = evaluation.predict_chart_logits(
            ddcl_base, chart, exp_ddcl, device=torch.device("cpu"), ddcl_batch_size=4
        )
        seen_batch_sizes: list[int] = []

        class _DdclSpy(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, prev_tokens, aux, **kwargs):
                seen_batch_sizes.append(int(prev_tokens.shape[0]))
                return self.inner(prev_tokens, aux, **kwargs)

        ddcl_spy = _DdclSpy(ddcl_base)
        ddcl_spy.eval()
        with (
            mock.patch(
                "stepcovnet.selection.evaluation.runtime.is_tpu_device",
                return_value=True,
            ),
            mock.patch(
                "stepcovnet.selection.evaluation.runtime.autocast_context",
                side_effect=lambda *_args, **_kwargs: contextlib.nullcontext(),
            ),
        ):
            tpu_logits = evaluation.predict_chart_logits(
                ddcl_spy, chart, exp_ddcl, device=torch.device("cpu"), ddcl_batch_size=4
            )
        self.assertEqual(seen_batch_sizes, [4, 4, 4])
        self.assertEqual(tpu_logits.shape, ref_logits.shape)
        np.testing.assert_allclose(tpu_logits, ref_logits, atol=1e-5, rtol=1e-5)

    def test_note_kind_marginal_aux_loss_and_ddcl_ctx128_training(self) -> None:
        """5-way note-kind LUT, marginal CE math, config validation, and DDCL smoke."""
        counts = [
            int(np.sum(np.equal(constants.ARROW_TO_NOTE_KIND, k))) for k in range(5)
        ]
        self.assertEqual(counts, [4, 11, 175, 65, 1])
        self.assertEqual(sum(counts), constants.N_ARROW_CLASSES)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("1000")]), 0)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("1100")]), 1)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("2000")]), 2)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("2030")]), 2)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("0030")]), 3)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("0000")]), 4)

        with self.assertRaises(ValueError):
            config.SelectionRunConfig(note_kind_aux_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(note_kind_class_weights=(1.0, 1.0))
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(note_kind_class_weights=(1.0, 0.0, 1.0, 1.0, 1.0))

        # Uniform logits -> loss for target class of kind k is exact -log(count_k / 256).
        uniform = torch.zeros(1, 5, constants.N_ARROW_CLASSES)
        kind_targets = torch.tensor(
            [
                [
                    _arrow_code("1000"),
                    _arrow_code("1100"),
                    _arrow_code("2000"),
                    _arrow_code("0030"),
                    _arrow_code("0000"),
                ]
            ],
            dtype=torch.long,
        )
        loss_u = losses.selection_note_kind_marginal_ce(uniform, kind_targets)
        expected_u = float(np.mean([-np.log(c / 256.0) for c in counts]))
        self.assertAlmostEqual(float(loss_u.item()), expected_u, places=5)

        # Uniform weight scaling [2,2,2,2,2] equals unweighted loss.
        loss_u_scaled = losses.selection_note_kind_marginal_ce(
            uniform, kind_targets, class_weights=(2.0, 2.0, 2.0, 2.0, 2.0)
        )
        self.assertAlmostEqual(float(loss_u_scaled.item()), expected_u, places=5)

        # Splitting probability evenly across two jump classes yields ~0 note-kind loss
        # and ignored (-100) positions receive zero gradient.
        split_logits = torch.full((1, 2, constants.N_ARROW_CLASSES), -30.0)
        split_logits[0, 0, _arrow_code("1001")] = 0.0
        split_logits[0, 0, _arrow_code("0110")] = 0.0
        split_logits = split_logits.requires_grad_(True)
        split_targets = torch.tensor([[_arrow_code("1100"), -100]], dtype=torch.long)
        loss_split = losses.selection_note_kind_marginal_ce(split_logits, split_targets)
        self.assertLess(float(loss_split.item()), 1e-6)
        loss_split.backward()
        assert split_logits.grad is not None
        self.assertEqual(float(split_logits.grad[0, 1].abs().max().item()), 0.0)

        all_ignored = torch.full((1, 3), -100, dtype=torch.long)
        loss_empty = losses.selection_note_kind_marginal_ce(
            uniform[:, :3, :], all_ignored
        )
        self.assertEqual(float(loss_empty.item()), 0.0)

        # Config serialization round-trip and checked-in ctx128 configs load cleanly.
        for cfg_name in (
            "configs/selection/ddcl_mert_allpad_large_ctx128_nkaux_cos56.json",
            "configs/selection/ddcl_mert_allpad_large_ctx128_eval_final_pad.json",
            "configs/selection/ddcl_mert_allpad_large_ctx128_eval_fraxtil.json",
        ):
            loaded = config.SelectionExperimentConfig.from_json(cfg_name)
            self.assertEqual(loaded.dataset.context_len, 128)
            self.assertAlmostEqual(loaded.run.note_kind_aux_loss_weight, 0.2)
            self.assertEqual(
                loaded.run.note_kind_class_weights, (1.0, 1.5, 1.5, 1.0, 1.0)
            )
            rt = config.SelectionExperimentConfig.from_dict(loaded.as_dict())
            self.assertEqual(rt.run.note_kind_class_weights, (1.0, 1.5, 1.5, 1.0, 1.0))

        # End-to-end 1-epoch DDCL smoke with context_len=128 and note-kind aux loss.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=False
            )
            out_dir = root / "ddcl_nkaux_ctx128"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=128,
                    ddcl_audio_steps=4,
                    ddcl_target_steps=8,
                    batch_size=2,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(32, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    use_ddcl_future_rhythm=True,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    panel_aux_loss_weight=0.15,
                    note_kind_aux_loss_weight=0.2,
                    note_kind_class_weights=(1.0, 1.5, 1.5, 1.0, 1.0),
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((out_dir / "best_acc.pt").is_file())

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


class MotifAccentIntegrationTest(unittest.TestCase):
    def test_config_slices_validation_and_json_roundtrip(self) -> None:
        ds = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
            use_mert_accent_input=True,
            use_motif_input=True,
            motif_min_lag_beats=4.0,
            motif_min_sim=0.80,
            motif_dropout_prob=0.25,
        )
        # 2 + 1 + 4 + 4 + 2 + 1 + 6 + 40 = 60
        self.assertEqual(ds.aux_dim, 60)
        self.assertEqual(ds.mert_accent_slice, (14, 20))
        self.assertEqual(ds.motif_slice, (20, 60))
        # Bidirectional audio_aux_indices includes mert_accent (non-causal)
        # and excludes causal hold_state, panel_recency, and motif slices.
        aud_idx = set(ds.audio_aux_indices)
        for col in range(14, 20):
            self.assertIn(col, aud_idx)
        for col in range(20, 60):
            self.assertNotIn(col, aud_idx)

        exp = config.SelectionExperimentConfig(
            dataset=ds,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
            ),
            run=config.SelectionRunConfig(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "cfg.json"
            exp.to_json(p)
            loaded = config.SelectionExperimentConfig.from_json(p)
            self.assertTrue(loaded.dataset.use_mert_accent_input)
            self.assertTrue(loaded.dataset.use_motif_input)
            self.assertAlmostEqual(loaded.dataset.motif_min_sim, 0.80)
            self.assertAlmostEqual(loaded.dataset.motif_dropout_prob, 0.25)
            self.assertTrue(loaded.model.use_ddcl_target_aux_skip)

        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json", motif_min_lag_beats=0.0
            )
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json", motif_min_sim=1.0
            )
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json", motif_dropout_prob=1.5
            )
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json", motif_version=4
            )
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(training_index_path="idx.json", motif_top_k=0)
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json", motif_fallback_min_lag_beats=-1.0
            )
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(ddcl_target_aux_skip_dim=0)

        # Motif v2 config width & JSON roundtrip.
        ds_v2 = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
            use_mert_accent_input=True,
            use_motif_input=True,
            motif_version=2,
            motif_top_k=5,
            motif_fallback_min_lag_beats=2.0,
        )
        self.assertEqual(ds_v2.motif_feature_dim, constants.MOTIF_V2_FEATURE_DIM)
        self.assertEqual(ds_v2.aux_dim, 104)
        self.assertEqual(ds_v2.motif_slice, (20, 104))
        self.assertEqual(ds_v2.active_motif_top_k, 5)
        self.assertAlmostEqual(ds_v2.active_motif_fallback_min_lag_beats or 0.0, 2.0)

        exp_v2 = config.SelectionExperimentConfig(
            dataset=ds_v2,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=128,
            ),
            run=config.SelectionRunConfig(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "cfg_v2.json"
            exp_v2.to_json(p)
            loaded_v2 = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(loaded_v2.dataset.motif_version, 2)
            self.assertEqual(loaded_v2.dataset.motif_top_k, 5)
            self.assertAlmostEqual(loaded_v2.dataset.motif_fallback_min_lag_beats, 2.0)
            self.assertEqual(loaded_v2.model.ddcl_target_aux_skip_dim, 128)

    def test_ddcl_motif_accent_train_eval_grounding_freerun_and_ensemble(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "ddcl_motif_accent"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    ddcl_audio_steps=4,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_difficulty_input=True,
                    use_density_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_min_lag_beats=2.0,
                    motif_min_sim=0.5,
                    motif_dropout_prob=0.5,
                    batch_size=4,
                    audio_cache_dtype="float16",
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(16, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    use_ddcl_future_rhythm=True,
                    use_ddcl_target_aux_skip=True,
                    mert_dim=_SMALL_MERT_DIM,
                    ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    note_kind_aux_loss_weight=0.2,
                    note_kind_class_weights=(1.0, 1.5, 1.5, 1.0, 1.0),
                    model_output_dir=str(out_dir),
                ),
            )
            val_charts = datasets.load_selection_split(exp.dataset, split="val")
            aux_clean = datasets.build_aux_features(val_charts[0], exp.dataset)
            aux_zeros = datasets.build_aux_features(
                val_charts[0], exp.dataset, audio_corruption="zeros"
            )
            self.assertEqual(aux_clean.shape[1], exp.dataset.aux_dim)
            acc_sl = exp.dataset.mert_accent_slice
            mot_sl = exp.dataset.motif_slice
            assert acc_sl is not None and mot_sl is not None
            np.testing.assert_array_equal(aux_zeros[:, acc_sl[0] : acc_sl[1]], 0.0)
            np.testing.assert_array_equal(aux_zeros[:, mot_sl[0] : mot_sl[1]], 0.0)

            # Verify cached clean lookup returns identical object on second call.
            acc_1 = val_charts[0].get_mert_accent_features(radius=3)
            acc_2 = val_charts[0].get_mert_accent_features(radius=3)
            self.assertIs(acc_1, acc_2)
            idx_1 = val_charts[0].get_motif_index(min_lag_beats=2.0, min_sim=0.5)
            idx_2 = val_charts[0].get_motif_index(min_lag_beats=2.0, min_sim=0.5)
            self.assertIs(idx_1, idx_2)

            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))

            # Verify motif_dropout_prob=1.0 actually zeroes motif columns during
            # training so target_aux_proj[:, mot_lo:mot_hi] receives zero gradient.
            exp_drop0 = config.SelectionExperimentConfig.from_dict(exp.as_dict())
            exp_drop0.dataset.motif_min_sim = 0.0
            exp_drop0.dataset.motif_dropout_prob = 0.0
            exp_drop0.run.weight_decay = 0.0
            exp_drop0.run.model_output_dir = str(root / "ddcl_md0")
            exp_drop1 = config.SelectionExperimentConfig.from_dict(exp.as_dict())
            exp_drop1.dataset.motif_min_sim = 0.0
            exp_drop1.dataset.motif_dropout_prob = 1.0
            exp_drop1.run.weight_decay = 0.0
            exp_drop1.run.model_output_dir = str(root / "ddcl_md1")
            trainers.train_selection(exp_drop0, device="cpu", precision="fp32")
            trainers.train_selection(exp_drop1, device="cpu", precision="fp32")
            m0, _, _ = models.load_selection_checkpoint(
                root / "ddcl_md0" / "last.pt", device="cpu"
            )
            m1, _, _ = models.load_selection_checkpoint(
                root / "ddcl_md1" / "last.pt", device="cpu"
            )
            assert isinstance(m0, models.DdclSelectionModel)
            assert isinstance(m1, models.DdclSelectionModel)
            self.assertIsNotNone(m0.target_aux_proj)
            assert m0.target_aux_proj is not None and m1.target_aux_proj is not None
            self.assertEqual(m0.target_aux_proj.weight.shape, (64, exp.dataset.aux_dim))
            self.assertFalse(
                torch.allclose(
                    m0.target_aux_proj.weight[:, mot_sl[0] : mot_sl[1]],
                    m1.target_aux_proj.weight[:, mot_sl[0] : mot_sl[1]],
                )
            )

            # Full grounding + free-run generation check.
            trained, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            g_rep = evaluation.diagnose_selection_grounding(
                trained, val_charts, loaded_exp, device=torch.device("cpu")
            )
            self.assertTrue(np.isfinite(g_rep["modes"]["none"]["micro"]["loss"]))
            self.assertTrue(np.isfinite(g_rep["modes"]["zeros"]["micro"]["loss"]))

            # Free-run generation must NOT depend on chart.arrow_codes (causal only!).
            ch_gt = val_charts[0]
            ch_zero_arrows = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            gen_a = evaluation.generate_chart_autoregressive(
                trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            gen_b = evaluation.generate_chart_autoregressive(
                trained,
                ch_zero_arrows,
                loaded_exp,
                device=torch.device("cpu"),
                greedy=True,
            )
            np.testing.assert_array_equal(gen_a, gen_b)

            # Ensemble free-run with motif-enabled checkpoint runs cleanly.
            ens_state = eval_selection_ensemble._init_member_state(
                trained, loaded_exp, ch_zero_arrows, device=torch.device("cpu")
            )
            self.assertIsNotNone(ens_state.motif_idx)
            ens_logits = eval_selection_ensemble._step_member_logits(
                ens_state,
                0,
                generated=[],
                holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
                last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
                has_active=np.zeros((constants.N_PANELS,), dtype=bool),
                device=torch.device("cpu"),
            )
            self.assertEqual(ens_logits.shape, (constants.N_ARROW_CLASSES,))
            self.assertTrue(np.all(np.isfinite(ens_logits)))

    def test_ddcl_motif_v2_train_eval_freerun_and_ensemble(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "ddcl_motif_v2"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    ddcl_audio_steps=4,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_difficulty_input=True,
                    use_density_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=2,
                    motif_min_lag_beats=4.0,
                    motif_min_sim=0.5,
                    motif_top_k=5,
                    motif_fallback_min_lag_beats=2.0,
                    motif_dropout_prob=0.25,
                    batch_size=4,
                    audio_cache_dtype="float16",
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(16, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    use_ddcl_future_rhythm=True,
                    use_ddcl_target_aux_skip=True,
                    ddcl_target_aux_skip_dim=128,
                    mert_dim=_SMALL_MERT_DIM,
                    ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    note_kind_aux_loss_weight=0.2,
                    note_kind_class_weights=(1.0, 1.5, 1.5, 1.0, 1.0),
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))

            trained, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            assert isinstance(trained, models.DdclSelectionModel)
            assert trained.target_aux_proj is not None
            self.assertEqual(trained.target_aux_proj.weight.shape, (128, 104))
            self.assertEqual(loaded_exp.dataset.motif_version, 2)

            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            aux_v2_a = datasets.build_aux_features(
                ch_gt, loaded_exp.dataset, mirror_mode=1
            )
            aux_v2_b = datasets.build_aux_features(
                ch_gt, loaded_exp.dataset, mirror_mode=1
            )
            self.assertIs(aux_v2_a, aux_v2_b)
            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            self.assertEqual(len(ch_zero._aux_cache), 0)
            aux_zero_clean = datasets.build_aux_features(
                ch_zero, loaded_exp.dataset, mirror_mode=1
            )
            self.assertIsNot(aux_v2_a, aux_zero_clean)
            gen_a = evaluation.generate_chart_autoregressive(
                trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            gen_b = evaluation.generate_chart_autoregressive(
                trained, ch_zero, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            np.testing.assert_array_equal(gen_a, gen_b)

            ens_state = eval_selection_ensemble._init_member_state(
                trained, loaded_exp, ch_zero, device=torch.device("cpu")
            )
            assert ens_state.motif_idx is not None
            self.assertIsNotNone(ens_state.motif_idx.cand_idx)
            ens_logits = eval_selection_ensemble._step_member_logits(
                ens_state,
                0,
                generated=[],
                holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
                last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
                has_active=np.zeros((constants.N_PANELS,), dtype=bool),
                device=torch.device("cpu"),
            )
            self.assertEqual(ens_logits.shape, (constants.N_ARROW_CLASSES,))
            self.assertTrue(np.all(np.isfinite(ens_logits)))

    def test_itgpt_mert_motif_v2_aux_head_skip_causal_no_leak_and_freerun(
        self,
    ) -> None:
        """ITGPT Motif v2 + aux_head_skip is strictly causal and leak-free."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "itgpt_v2_out"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=2,
                    context_len=16,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_density_input=True,
                    use_difficulty_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=2,
                    motif_top_k=5,
                    motif_fallback_min_lag_beats=2.0,
                    motif_dropout_prob=0.25,
                ),
                model=config.SelectionModelConfig(
                    model_type="itgpt_transformer",
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    use_rvq=False,
                    use_mert_attack_sustain=True,
                    use_abs_pos=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    use_itgpt_aux_head_skip=True,
                    itgpt_aux_head_skip_dim=64,
                    prophetnet_horizons=1,
                    history_dropout_max=0.0,
                    history_dropout_warmup_steps=1,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    rdrop_kl_weight=0.5,
                    panel_aux_loss_weight=0.15,
                    note_kind_aux_loss_weight=0.2,
                    note_kind_class_weights=(1.0, 1.5, 1.5, 1.0, 1.0),
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))

            trained, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            assert isinstance(trained, models.ItgptSelectionModel)
            self.assertIsNotNone(trained.aux_head_skip)
            self.assertEqual(loaded_exp.dataset.aux_dim, 104)

            # Default config keeps aux_head_skip disabled for backward compatibility.
            default_model = models.ItgptSelectionModel(
                aux_dim=104,
                audio_feature_type="mert",
                context_len=16,
                audio_radius=2,
                d_model=32,
                n_heads=4,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                use_rvq=False,
            )
            self.assertIsNone(default_model.aux_head_skip)

            # Audio encoder must ignore motif, hold_state, and panel_recency slices.
            trained.eval()
            torch.manual_seed(0)
            prev_t = torch.randint(0, constants.VOCAB_SIZE, (1, 12), dtype=torch.long)
            aux_a = torch.randn((1, 12, 104), dtype=torch.float32)
            aux_b = aux_a.clone()
            for sl in (
                loaded_exp.dataset.hold_state_slice,
                loaded_exp.dataset.panel_recency_slice,
                loaded_exp.dataset.motif_slice,
            ):
                assert sl is not None
                aux_b[:, :, sl[0] : sl[1]] += 7.5
            step_aud = torch.randn((1, 12, 5, _SMALL_MERT_DIM), dtype=torch.float32)
            valid_m = torch.ones((1, 12), dtype=torch.bool)
            with torch.no_grad():
                ctx_a, _ = trained.encode_audio_context(
                    step_aud, aux_a, valid_mask=valid_m
                )
                ctx_b, _ = trained.encode_audio_context(
                    step_aud, aux_b, valid_mask=valid_m
                )
                torch.testing.assert_close(ctx_a, ctx_b, atol=0.0, rtol=0.0)

                # Strict causality: mutating step_aux / prev_tokens after k=5
                # must leave logits[:, :6] bit-exact identical.
                prev_fut = prev_t.clone()
                prev_fut[:, 6:] = (prev_fut[:, 6:] + 13) % constants.VOCAB_SIZE
                aux_fut = aux_a.clone()
                aux_fut[:, 6:, :] += 5.0
                out_a = trained(
                    prev_t,
                    aux_a,
                    step_aux=aux_a,
                    audio_ctx=ctx_a,
                    valid_mask=valid_m,
                )["logits"]
                out_fut = trained(
                    prev_fut,
                    aux_a,
                    step_aux=aux_fut,
                    audio_ctx=ctx_a,
                    valid_mask=valid_m,
                )["logits"]
                torch.testing.assert_close(
                    out_a[:, :6], out_fut[:, :6], atol=1e-6, rtol=1e-6
                )

            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            gen_a = evaluation.generate_chart_autoregressive(
                trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            gen_b = evaluation.generate_chart_autoregressive(
                trained, ch_zero, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            np.testing.assert_array_equal(gen_a, gen_b)

            ens_state = eval_selection_ensemble._init_member_state(
                trained, loaded_exp, ch_zero, device=torch.device("cpu")
            )
            ens_logits = eval_selection_ensemble._step_member_logits(
                ens_state,
                0,
                generated=[],
                holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
                last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
                has_active=np.zeros((constants.N_PANELS,), dtype=bool),
                device=torch.device("cpu"),
            )
            self.assertEqual(ens_logits.shape, (constants.N_ARROW_CLASSES,))
            self.assertTrue(np.all(np.isfinite(ens_logits)))

    def test_mert_mirror_dir_and_posix_mmap_zero_copy(self) -> None:
        """STEPCOVNET_MERT_MIRROR_DIR resolves float16 2D MERT via read-only mmap."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "final_data"
            root.mkdir()
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True
            )
            mirror_root = pathlib.Path(tmp) / "ext4_mirror"
            for src_npy in root.rglob("*.mert.npy"):
                rel = src_npy.relative_to(root)
                dst = mirror_root / root.name / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                arr = np.load(src_npy)
                if arr.ndim == 3:
                    arr = arr.mean(axis=1)
                np.save(dst, arr.astype(np.float16))

            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                audio_cache_dtype="float16",
                lazy_audio_cache_size=8,
            )
            old_env = os.environ.get("STEPCOVNET_MERT_MIRROR_DIR")
            try:
                os.environ["STEPCOVNET_MERT_MIRROR_DIR"] = str(mirror_root)
                charts = datasets.load_selection_split(ds_cfg, split="train")
                aud = charts[0].load_song_audio()
                assert aud is not None
                self.assertEqual(aud.dtype, np.float16)
                self.assertEqual(aud.ndim, 2)
                self.assertFalse(aud.flags.writeable)
                if os.name == "posix":
                    self.assertIsInstance(aud, np.memmap)
                win = datasets.gather_step_audio_windows(
                    aud, charts[0].times_sec[:8], radius=2
                )
                self.assertEqual(win.dtype, np.float16)
                self.assertEqual(win.shape, (8, 5, constants.MERT_DIM))
            finally:
                if old_env is None:
                    os.environ.pop("STEPCOVNET_MERT_MIRROR_DIR", None)
                else:
                    os.environ["STEPCOVNET_MERT_MIRROR_DIR"] = old_env

    def test_ddc_motif_v2_aux_head_skip_causal_and_skip_step_audio(self) -> None:
        """Verify DDC aux-head skip causality, incremental parity, and no step_audio."""
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = _write_synthetic_selection_dataset(
                pathlib.Path(tmp), with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=tmp,
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                context_len=16,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=2,
                motif_top_k=3,
                motif_fallback_min_lag_beats=2.0,
                batch_size=2,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=32,
                lstm_layers=2,
                dropout_rate=0.0,
                use_bag_of_arrows=True,
                use_ddc_aux_head_skip=True,
                ddc_aux_head_skip_dim=24,
            )
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=mc_cfg,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(pathlib.Path(tmp) / "out_ddc_v2"),
                ),
            )
            charts = datasets.load_selection_split(ds_cfg, split="train")
            rng = np.random.default_rng(7)
            batch_no_aud = datasets.sample_sequence_batch(
                charts, ds_cfg, rng, batch_size=2, include_step_audio=False
            )
            self.assertNotIn("step_audio", batch_no_aud)

            model = models.build_selection_model(exp)
            self.assertIsNotNone(model.aux_head_skip)
            model.eval()

            prev_t = torch.from_numpy(batch_no_aud["prev_tokens"][:1, :10])
            aux_t = torch.from_numpy(batch_no_aud["aux"][:1, :10])
            with torch.no_grad():
                full_logits = model(prev_t, aux_t)["logits"]

                # Strict causality: perturbing t=5..9 must not alter t=0..4
                aux_pert = aux_t.clone()
                aux_pert[:, 5:, :] = aux_pert[:, 5:, :] + 3.5
                prev_pert = prev_t.clone()
                prev_pert[:, 5:] = 7
                pert_logits = model(prev_pert, aux_pert)["logits"]
                self.assertTrue(
                    torch.allclose(full_logits[:, :5], pert_logits[:, :5], atol=1e-5)
                )

                # Incremental hidden-state parity step-by-step
                hidden = None
                inc_steps = []
                for t in range(10):
                    out_t = model(
                        prev_t[:, t : t + 1], aux_t[:, t : t + 1], hidden=hidden
                    )
                    hidden = out_t["hidden"]
                    inc_steps.append(out_t["logits"])
                inc_logits = torch.cat(inc_steps, dim=1)
                self.assertTrue(torch.allclose(full_logits, inc_logits, atol=1e-5))

            # Full train + free-run smoke test
            trainers.train_selection(exp, device=torch.device("cpu"))
            gen = evaluation.generate_chart_autoregressive(
                model,
                charts[0],
                exp,
                device=torch.device("cpu"),
                greedy=True,
                enforce_validity=True,
            )
            self.assertEqual(gen.shape, (charts[0].n_steps,))

    def test_tier_c_config_defaults_and_slices(self) -> None:
        """All Tier-C flags default False; motif_version=3 defaults motif_top_k=8."""
        ds_def = config.SelectionDatasetConfig(training_index_path="idx.json")
        mc_def = config.SelectionModelConfig()
        self.assertEqual(ds_def.motif_version, 1)
        self.assertEqual(ds_def.motif_top_k, 5)
        self.assertFalse(ds_def.use_foot_stance_input)
        self.assertFalse(ds_def.use_sustain_to_next_input)
        self.assertFalse(ds_def.use_motif_v3_prev_cont)
        self.assertFalse(mc_def.use_motif_v3_attention)
        self.assertFalse(mc_def.use_motif_v3_pointer_copy)
        self.assertFalse(mc_def.use_biaudio_encoder)
        self.assertFalse(config.uses_motif_v3(ds_def, mc_def))

        ds_v3 = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
            use_mert_accent_input=True,
            use_motif_input=True,
            motif_version=3,
            use_foot_stance_input=True,
            use_sustain_to_next_input=True,
        )
        self.assertEqual(ds_v3.motif_top_k, 8)
        self.assertEqual(ds_v3.active_motif_top_k, 8)
        self.assertEqual(ds_v3.motif_feature_dim, 84)
        # 104 (v2) + 15 (foot_stance) + 6 (sustain_to_next) = 125
        self.assertEqual(ds_v3.aux_dim, 125)
        self.assertEqual(ds_v3.foot_stance_slice, (104, 119))
        self.assertEqual(ds_v3.sustain_to_next_slice, (119, 125))
        aud_idx = set(ds_v3.audio_aux_indices)
        for col in range(104, 119):
            self.assertNotIn(col, aud_idx)
        for col in range(119, 125):
            self.assertIn(col, aud_idx)

        mc_v3 = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=32,
            n_heads=4,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            use_rvq=False,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=24,
            use_biaudio_encoder=True,
            biaudio_layers=2,
        )
        self.assertEqual(config.effective_motif_top_k(ds_v3, mc_v3), 8)
        self.assertEqual(config.effective_motif_v3_num_candidates(ds_v3, mc_v3), 8)
        ds_prev_cont = dataclasses.replace(ds_v3, use_motif_v3_prev_cont=True)
        self.assertEqual(config.effective_motif_top_k(ds_prev_cont, mc_v3), 8)
        self.assertEqual(
            config.effective_motif_v3_num_candidates(ds_prev_cont, mc_v3), 10
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "tier_c.json"
            config.SelectionExperimentConfig(
                dataset=ds_prev_cont, model=mc_v3, run=config.SelectionRunConfig()
            ).to_json(p)
            loaded = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(loaded.dataset.motif_version, 3)
            self.assertEqual(loaded.dataset.motif_top_k, 8)
            self.assertTrue(loaded.dataset.use_motif_v3_prev_cont)
            self.assertTrue(loaded.dataset.use_foot_stance_input)
            self.assertTrue(loaded.dataset.use_sustain_to_next_input)
            self.assertTrue(loaded.model.use_motif_v3_attention)
            self.assertTrue(loaded.model.use_motif_v3_pointer_copy)
            self.assertEqual(loaded.model.motif_v3_dim, 24)
            self.assertTrue(loaded.model.use_biaudio_encoder)

        # Default models leave Motif v3 and biaudio modules disabled.
        default_itgpt = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_def,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    use_rvq=False,
                ),
                run=config.SelectionRunConfig(),
            )
        )
        assert isinstance(default_itgpt, models.ItgptSelectionModel)
        self.assertIsNone(default_itgpt.motif_v3_head)
        self.assertIsNone(default_itgpt.biaudio_encoder)

        with self.assertRaises(ValueError):
            models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_def,
                    model=mc_v3,
                    run=config.SelectionRunConfig(),
                )
            )

    def test_causal_foot_stance_klein4_equivariance_and_semantics(self) -> None:
        """Verify causal 2-foot stance semantics, causality, and Klein-4 equivariance."""
        codes = np.array(
            [
                _arrow_code("0100"),  # 0: D (unanchored -> last_foot=none, consec_DU=1)
                _arrow_code("1000"),  # 1: L (anchored L, consec_DU=0)
                _arrow_code("0100"),  # 2: D (alt R on D, consec_DU=1)
                _arrow_code("0001"),  # 3: R -> crossed? Wait: L goes to R? Let's trace:
                _arrow_code("1000"),  # 4: L
                _arrow_code("2000"),  # 5: L hold start
                _arrow_code("3000"),  # 6: L hold end
                _arrow_code("1001"),  # 7: L+R jump
                _arrow_code("0010"),  # 8: U
                _arrow_code("1100"),  # 9: L+D jump
                _arrow_code("0110"),  # 10: D+U jump
                _arrow_code("0000"),  # 11: empty
            ],
            dtype=np.int64,
        )
        # Re-craft step 3 to test true crossover (L on 3 while R on 1):
        codes[3] = _arrow_code("0001")  # after L(1), D(2)->R, next step alt L on 3!
        beats = np.arange(len(codes), dtype=np.float64) * 0.5
        times = beats * 0.4
        fs = hold_state.compute_causal_foot_stance(codes, beats, times)
        self.assertEqual(fs.shape, (len(codes), constants.FOOT_STANCE_DIM))

        # Step 0: initial empty state (last_foot=none, jump/hold_end saturated 1.0)
        np.testing.assert_allclose(fs[0, :3], [0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(fs[0, 3:11], 0.0, atol=1e-6)
        self.assertAlmostEqual(float(fs[0, 11]), 0.0, places=6)
        self.assertAlmostEqual(float(fs[0, 12]), 0.0, places=6)
        self.assertAlmostEqual(float(fs[0, 13]), 1.0, places=6)
        self.assertAlmostEqual(float(fs[0, 14]), 1.0, places=6)

        # Step 1 (after D): last_foot still none (Klein-4 safe!), consec_DU = 1
        np.testing.assert_allclose(fs[1, :3], [0.0, 0.0, 1.0], atol=1e-6)
        self.assertGreater(float(fs[1, 12]), 0.0)

        # Step 2 (after L): last_foot=L, foot_L=0, consec_DU=0
        np.testing.assert_allclose(fs[2, :3], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(fs[2, 3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(float(fs[2, 12]), 0.0, places=6)

        # Step 3 (after D by R): last_foot=R, foot_L=0, foot_R=1, not crossed
        np.testing.assert_allclose(fs[3, :3], [0.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(fs[3, 7:11], [0.0, 1.0, 0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(float(fs[3, 11]), 0.0, places=6)

        # Step 4 (after R pressed by L): foot_L=3, foot_R=1 -> crossed=1.0!
        np.testing.assert_allclose(fs[4, :3], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(fs[4, 3:7], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
        self.assertAlmostEqual(float(fs[4, 11]), 1.0, places=6)

        # Step 7 (immediately after hold_end at 6): steps_since_hold_end == 0.0
        self.assertAlmostEqual(float(fs[7, 14]), 0.0, places=6)

        # Step 8 (immediately after jump at 7): steps_since_jump == 0.0, last_foot=none
        self.assertAlmostEqual(float(fs[8, 13]), 0.0, places=6)
        np.testing.assert_allclose(fs[8, :3], [0.0, 0.0, 1.0], atol=1e-6)

        # Strict causality: mutating codes[k:] leaves fs[:k+1] unchanged.
        for k in (1, 4, 7):
            mut = codes.copy()
            mut[k:] = _arrow_code("0010")
            fs_mut = hold_state.compute_causal_foot_stance(mut, beats, times)
            np.testing.assert_allclose(fs[: k + 1], fs_mut[: k + 1], atol=1e-6)

        # Klein-4 mirror equivariance across all 4 modes on both structured & random charts.
        rng = np.random.default_rng(123)
        rand_codes = rng.integers(0, constants.N_ARROW_CLASSES, size=48, dtype=np.int64)
        rand_beats = np.cumsum(rng.choice([0.25, 0.5, 1.0], size=48))
        rand_times = rand_beats * 0.4
        for seq, seq_b, seq_t in (
            (codes, beats, times),
            (rand_codes, rand_beats, rand_times),
        ):
            base_fs = hold_state.compute_causal_foot_stance(seq, seq_b, seq_t)
            for mode in constants.MIRROR_MODES:
                mir_codes = hold_state.mirror_arrow_codes(seq, mode)
                fs_from_mir = hold_state.compute_causal_foot_stance(
                    mir_codes, seq_b, seq_t
                )
                fs_mirrored = hold_state.mirror_foot_stance_features(base_fs, mode)
                np.testing.assert_allclose(fs_from_mir, fs_mirrored, atol=1e-6)

    def test_sustain_to_next_and_motif_v3_candidates_causality_and_klein4(self) -> None:
        """Verify sustain-to-next rhythm/audio and Motif v3 candidate causality + K4."""
        n = 10
        times = np.arange(n, dtype=np.float64) * 0.25
        dp = np.array(
            [0.0, 0.25, 0.25, 0.25, 0.5, 0.20, 1.0, 0.25, 0.25, 0.25], dtype=np.float32
        )
        dn = np.array(
            [0.25, 0.25, 0.25, 0.5, 0.20, 1.0, 0.25, 0.25, 0.25, 0.0], dtype=np.float32
        )
        rng = np.random.default_rng(7)
        song_aud = rng.normal(size=(300, _SMALL_MERT_DIM)).astype(np.float32)

        s2n = motif.compute_sustain_to_next_features(
            song_aud, times, dp, dn, radius=3, audio_corruption="none"
        )
        s2n_zero = motif.compute_sustain_to_next_features(
            song_aud, times, dp, dn, radius=3, audio_corruption="zeros"
        )
        self.assertEqual(s2n.shape, (n, constants.SUSTAIN_TO_NEXT_DIM))
        # Step 5 has dp=0.20 <= 0.26 and dn=1.0 >= 0.75 -> is_fast_into_gap = 1.0
        self.assertAlmostEqual(float(s2n[5, 5]), 1.0, places=6)
        self.assertAlmostEqual(float(s2n[0, 5]), 0.0, places=6)
        self.assertAlmostEqual(float(s2n[4, 5]), 0.0, places=6)
        # Multi-horizon dt_next[t+1] and dt_next[t+2] match shifted dt_next[t].
        np.testing.assert_allclose(s2n[:-1, 3], s2n[1:, 2], atol=1e-6)
        np.testing.assert_allclose(s2n[:-2, 4], s2n[2:, 2], atol=1e-6)
        # Zeros corruption clears audio columns 0..1 while keeping rhythm columns 2..5.
        np.testing.assert_allclose(s2n_zero[:, :2], 0.0, atol=1e-6)
        np.testing.assert_allclose(s2n_zero[:, 2:], s2n[:, 2:], atol=1e-6)

        # Motif v3 candidate extraction: test j+1 == t strict causality + sequence/step parity.
        codes = np.array(
            [
                _arrow_code("1000"),
                _arrow_code("0100"),
                _arrow_code("0010"),
                _arrow_code("0001"),
                _arrow_code("1000"),
                _arrow_code("0100"),
                _arrow_code("0010"),
                _arrow_code("0001"),
                _arrow_code("2000"),
                _arrow_code("3000"),
            ],
            dtype=np.int64,
        )
        cand_idx = np.full((n, 3), -1, dtype=np.int64)
        cand_sim = np.zeros((n, 3), dtype=np.float32)
        cand_lag = np.zeros((n, 3), dtype=np.float32)
        # At t=5: cand 0 is j=4 (j+1 == 5 -> MUST NOT read arrow[5]!), cand 1 is j=1 (j+1=2 < 5)
        cand_idx[5, 0], cand_sim[5, 0], cand_lag[5, 0] = 4, 0.95, 1.0
        cand_idx[5, 1], cand_sim[5, 1], cand_lag[5, 1] = 1, 0.90, 4.0
        # At t=4: cand 0 is j=0 (exact m_star=0), cand 1 is j=3 (L<->R m_star=1, j+1=4 -> at t=5, j_cont+1 == 5!)
        cand_idx[4, 0], cand_sim[4, 0], cand_lag[4, 0] = 0, 0.92, 4.0
        cand_idx[4, 1], cand_sim[4, 1], cand_lag[4, 1] = 3, 0.88, 1.0
        # At t=5: put a non-causal j=5 in slot 0? Actually cand_idx[5,0]=4 == (t=6)-2 is causal for t=6;
        # set cand_idx[5, 2]=5 (wait slots=2) -> test t=6 step-by-step causality with codes[:6]!
        m_idx = motif.CausalMotifIndex(
            match_idx=cand_idx[:, 0].copy(),
            match_sim=cand_sim[:, 0].copy(),
            match_beat_lag=cand_lag[:, 0].copy(),
            cand_idx=cand_idx,
            cand_sim=cand_sim,
            cand_beat_lag=cand_lag,
        )
        cf_seq, ct_seq, cv_seq = motif.compute_motif_v3_candidates_sequence(
            codes, m_idx, min_sim=0.75
        )
        # Step-by-step parity across all t.
        for t in range(n):
            cf_s, ct_s, cv_s = motif.motif_v3_candidates_for_step(
                t, codes[:t], m_idx, min_sim=0.75
            )
            np.testing.assert_allclose(cf_seq[t], cf_s, atol=1e-6)
            np.testing.assert_array_equal(ct_seq[t], ct_s)
            np.testing.assert_array_equal(cv_seq[t], cv_s)

        # At t=5, cand 0 (j=4, j+1 == t) has has_next=0 and zeros in [39:55];
        # cand 1 (j=1, j+1 == 2 < 5) has has_next=1 and arrow[2] in [39:55].
        self.assertAlmostEqual(float(cf_seq[5, 0, 38]), 0.0, places=6)
        np.testing.assert_allclose(cf_seq[5, 0, 39:55], 0.0, atol=1e-6)
        self.assertAlmostEqual(float(cf_seq[5, 1, 38]), 1.0, places=6)
        np.testing.assert_allclose(
            cf_seq[5, 1, 39:55], constants.BAG_OF_ARROWS_TABLE[codes[2], :16], atol=1e-6
        )

        # Mutating codes[5:] must leave cf_seq[:6] & ct_seq[:6] bit-exact!
        codes_mut = codes.copy()
        codes_mut[5:] = _arrow_code("1111")
        cf_mut, ct_mut, cv_mut = motif.compute_motif_v3_candidates_sequence(
            codes_mut, m_idx, min_sim=0.75
        )
        np.testing.assert_allclose(cf_seq[:6], cf_mut[:6], atol=1e-6)
        np.testing.assert_array_equal(ct_seq[:6], ct_mut[:6])
        np.testing.assert_array_equal(cv_seq[:6], cv_mut[:6])

        # Klein-4 equivariance: prev1/prev2/prev3 alignment masks [7:19] are invariant
        # and cand_targets permute by MIRROR_TABLES[mode].
        for mode in constants.MIRROR_MODES:
            mir = hold_state.mirror_arrow_codes(codes, mode)
            cf_m, ct_m, cv_m = motif.compute_motif_v3_candidates_sequence(
                mir, m_idx, min_sim=0.75
            )
            np.testing.assert_allclose(cf_m[..., 7:19], cf_seq[..., 7:19], atol=1e-6)
            expected_ct = np.where(
                cv_seq[..., np.newaxis], constants.MIRROR_TABLES[mode, ct_seq], 0
            )
            np.testing.assert_array_equal(ct_m, expected_ct)
            np.testing.assert_array_equal(cv_m, cv_seq)

        # include_prev_cont=True appends 2 causal continuation rows (j_{t-1}+1 aligned by t-1's m_star).
        cf_pc, ct_pc, cv_pc = motif.compute_motif_v3_candidates_sequence(
            codes, m_idx, min_sim=0.75, include_prev_cont=True
        )
        self.assertEqual(cf_pc.shape, (n, 5, constants.MOTIF_V3_CAND_DIM))
        self.assertEqual(ct_pc.shape, (n, 5, 4))
        self.assertEqual(cv_pc.shape, (n, 5))
        np.testing.assert_allclose(cf_pc[:, :3], cf_seq, atol=1e-6)
        # Step-by-step bit-exact parity across all t.
        for t in range(n):
            cf_s, ct_s, cv_s = motif.motif_v3_candidates_for_step(
                t, codes[:t], m_idx, min_sim=0.75, include_prev_cont=True
            )
            np.testing.assert_allclose(cf_pc[t], cf_s, atol=1e-6)
            np.testing.assert_array_equal(ct_pc[t], ct_s)
            np.testing.assert_array_equal(cv_pc[t], cv_s)
        # At t=5: slot 3 (r=0, j_prev=0, m_star=0 -> j_cont=1, has_next=1) & slot 4 (r=1, j_prev=3, m_star=1 -> j_cont=4, has_next=0).
        self.assertTrue(bool(cv_pc[5, 3]))
        self.assertEqual(int(ct_pc[5, 3, 0]), int(codes[1]))
        self.assertAlmostEqual(float(cf_pc[5, 3, 38]), 1.0, places=6)
        self.assertTrue(bool(cv_pc[5, 4]))
        self.assertEqual(int(ct_pc[5, 4, 0]), int(constants.MIRROR_TABLES[1, codes[4]]))
        self.assertAlmostEqual(float(cf_pc[5, 4, 38]), 0.0, places=6)
        np.testing.assert_allclose(cf_pc[5, 4, 39:55], 0.0, atol=1e-6)
        # Future mutation causality <= 1e-6 and Klein-4 equivariance for prev_cont.
        cf_pc_mut, ct_pc_mut, cv_pc_mut = motif.compute_motif_v3_candidates_sequence(
            codes_mut, m_idx, min_sim=0.75, include_prev_cont=True
        )
        np.testing.assert_allclose(cf_pc[:6], cf_pc_mut[:6], atol=1e-6)
        np.testing.assert_array_equal(ct_pc[:6], ct_pc_mut[:6])
        np.testing.assert_array_equal(cv_pc[:6], cv_pc_mut[:6])
        for mode in constants.MIRROR_MODES:
            mir = hold_state.mirror_arrow_codes(codes, mode)
            cf_m, ct_m, cv_m = motif.compute_motif_v3_candidates_sequence(
                mir, m_idx, min_sim=0.75, include_prev_cont=True
            )
            np.testing.assert_allclose(cf_m[..., 7:19], cf_pc[..., 7:19], atol=1e-6)
            expected_ct = np.where(
                cv_pc[..., np.newaxis], constants.MIRROR_TABLES[mode, ct_pc], 0
            )
            np.testing.assert_array_equal(ct_m, expected_ct)
            np.testing.assert_array_equal(cv_m, cv_pc)

    def test_tier_c_itgpt_causality_freerun_parity_and_train_eval(self) -> None:
        """Full Tier-C ITGPT: train/eval, label-free biaudio, causality <=1e-6, parity <=1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "itgpt_tier_c"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=2,
                    context_len=32,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_difficulty_input=True,
                    use_density_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=3,
                    motif_min_lag_beats=1.0,
                    motif_min_sim=0.0,
                    motif_top_k=8,
                    motif_fallback_min_lag_beats=0.5,
                    motif_dropout_prob=0.25,
                    use_foot_stance_input=True,
                    use_sustain_to_next_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    use_rvq=False,
                    use_mert_attack_sustain=True,
                    use_abs_pos=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    use_itgpt_aux_head_skip=True,
                    itgpt_aux_head_skip_dim=32,
                    prophetnet_horizons=1,
                    history_dropout_max=0.0,
                    history_dropout_warmup_steps=1,
                    mert_dim=_SMALL_MERT_DIM,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=32,
                    use_biaudio_encoder=True,
                    biaudio_layers=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))

            trained, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            assert isinstance(trained, models.ItgptSelectionModel)
            self.assertIsNotNone(trained.motif_v3_head)
            self.assertIsNotNone(trained.biaudio_encoder)
            trained.eval()

            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            n = ch_gt.n_steps
            aux_gt = datasets.build_aux_features(ch_gt, loaded_exp.dataset)
            cf_gt, ct_gt, cv_gt = ch_gt.get_motif_v3_candidates(
                loaded_exp.dataset, top_k=8
            )
            song_aud = ch_gt.load_song_audio()
            assert song_aud is not None
            step_aud = datasets.gather_step_audio_windows(
                song_aud, ch_gt.times_sec, radius=loaded_exp.dataset.audio_radius
            )
            prev_np = np.empty((n,), dtype=np.int64)
            prev_np[0] = constants.START_TOKEN_ID
            prev_np[1:] = ch_gt.arrow_codes[:-1]

            prev_t = torch.from_numpy(prev_np[np.newaxis])
            aux_t = torch.from_numpy(aux_gt[np.newaxis])
            aud_t = torch.from_numpy(step_aud[np.newaxis]).float()
            cf_t = torch.from_numpy(cf_gt[np.newaxis])
            ct_t = torch.from_numpy(ct_gt[np.newaxis])
            cv_t = torch.from_numpy(cv_gt[np.newaxis])
            valid_m = torch.ones((1, n), dtype=torch.bool)

            with torch.no_grad():
                # 1. Biaudio encoder strictly ignores hold/recency/foot/motif label slices.
                aux_mut_labels = aux_t.clone()
                for sl in (
                    loaded_exp.dataset.hold_state_slice,
                    loaded_exp.dataset.panel_recency_slice,
                    loaded_exp.dataset.motif_slice,
                    loaded_exp.dataset.foot_stance_slice,
                ):
                    assert sl is not None
                    aux_mut_labels[:, :, sl[0] : sl[1]] += 9.0
                ac_a, _ = trained.encode_audio_context(aud_t, aux_t, valid_mask=valid_m)
                ac_b, _ = trained.encode_audio_context(
                    aud_t, aux_mut_labels, valid_mask=valid_m
                )
                torch.testing.assert_close(ac_a, ac_b, atol=0.0, rtol=0.0)
                bi_a = trained.encode_biaudio_context(
                    aux_t, audio_ctx=ac_a, valid_mask=valid_m
                )
                bi_b = trained.encode_biaudio_context(
                    aux_mut_labels, audio_ctx=ac_b, valid_mask=valid_m
                )
                torch.testing.assert_close(bi_a, bi_b, atol=0.0, rtol=0.0)

                # 2. Strict <= 1e-6 autoregressive causality on future labels (t >= k).
                k = n // 2
                prev_fut = prev_t.clone()
                prev_fut[:, k:] = (prev_fut[:, k:] + 11) % constants.VOCAB_SIZE
                aux_fut = aux_t.clone()
                for sl in (
                    loaded_exp.dataset.hold_state_slice,
                    loaded_exp.dataset.panel_recency_slice,
                    loaded_exp.dataset.motif_slice,
                    loaded_exp.dataset.foot_stance_slice,
                ):
                    assert sl is not None
                    aux_fut[:, k:, sl[0] : sl[1]] += 4.5
                cf_fut = cf_t.clone()
                cf_fut[:, k:, :, :] += 2.0
                ct_fut = ct_t.clone()
                ct_fut[:, k:, :, :] = (
                    ct_fut[:, k:, :, :] + 3
                ) % constants.N_ARROW_CLASSES
                cv_fut = cv_t.clone()
                cv_fut[:, k:, :] = ~cv_fut[:, k:, :]

                out_a = trained(
                    prev_t,
                    aux_t,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_t,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                    return_future=False,
                )["logits"]
                out_fut = trained(
                    prev_fut,
                    aux_fut,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_fut,
                    motif_cand_targets=ct_fut,
                    motif_cand_valid=cv_fut,
                    return_future=False,
                )["logits"]
                torch.testing.assert_close(
                    out_a[:, :k], out_fut[:, :k], atol=1e-6, rtol=1e-6
                )

            # 3. Teacher-forced vs incremental autoregressive logit parity <= 1e-5.
            tf_logits = evaluation.predict_chart_logits(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            state = evaluation._init_ensemble_member_state(
                trained, loaded_exp, ch_gt, device=torch.device("cpu")
            )
            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
            has_active = np.zeros((constants.N_PANELS,), dtype=bool)
            foot_st = hold_state.FootStanceState()
            inc_logits = np.zeros_like(tf_logits)
            for t in range(n):
                inc_logits[t] = evaluation._step_ensemble_member_logits(
                    state,
                    t,
                    generated=ch_gt.arrow_codes[:t],
                    holding=holding,
                    last_active_beat=last_active,
                    has_active=has_active,
                    device=torch.device("cpu"),
                    foot_state=foot_st,
                )
                code_t = int(ch_gt.arrow_codes[t])
                holding = hold_state.update_hold_state(holding, code_t)
                last_active, has_active = hold_state.update_panel_recency_state(
                    last_active, has_active, code_t, float(ch_gt.beats[t])
                )
                foot_st = hold_state.update_foot_stance_state(
                    foot_st, code_t, float(ch_gt.beats[t]), float(ch_gt.times_sec[t])
                )
            np.testing.assert_allclose(tf_logits, inc_logits, atol=1e-5, rtol=1e-5)

            # 4. Free-run generation must NOT depend on chart.arrow_codes.
            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            gen_a = evaluation.generate_chart_autoregressive(
                trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            gen_b = evaluation.generate_chart_autoregressive(
                trained, ch_zero, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            np.testing.assert_array_equal(gen_a, gen_b)

            # 5. Grounding diagnostics run cleanly.
            g_rep = evaluation.diagnose_selection_grounding(
                trained, val_charts, loaded_exp, device=torch.device("cpu")
            )
            self.assertTrue(np.isfinite(g_rep["modes"]["none"]["micro"]["loss"]))

            # 6. K4-TTA Klein-4 equivariance with Motif v3 + K4 pointer-copy + 2-foot stance + biaudio.
            k4_orig = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            ch_gt_lr = dataclasses.replace(
                ch_gt,
                arrow_codes=hold_state.mirror_arrow_codes(ch_gt.arrow_codes, 1),
                hold_states=hold_state.mirror_panel_features(ch_gt.hold_states, 1),
                panel_recency=(
                    hold_state.mirror_panel_features(ch_gt.panel_recency, 1)
                    if ch_gt.panel_recency is not None
                    else None
                ),
                foot_stance=(
                    hold_state.mirror_foot_stance_features(ch_gt.foot_stance, 1)
                    if ch_gt.foot_stance is not None
                    else None
                ),
            )
            k4_lr = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt_lr, loaded_exp, device=torch.device("cpu")
            )
            np.testing.assert_allclose(
                k4_orig,
                hold_state.mirror_class_distribution(k4_lr, 1),
                atol=1e-4,
            )

    def test_tier_c_ddc_and_ddcl_causality_parity_and_ensemble(self) -> None:
        """Verify Tier-C features on DDC + DDCL: train, causality <=1e-6, parity <=1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=8,
                motif_fallback_min_lag_beats=0.5,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
            )

            ddc_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=32,
                    lstm_layers=2,
                    dropout_rate=0.0,
                    use_ddc_aux_head_skip=True,
                    ddc_aux_head_skip_dim=24,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=24,
                    use_biaudio_encoder=True,
                    biaudio_layers=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(root / "ddc_tier_c"),
                ),
            )
            ddcl_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    fc_dims=(16, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    use_ddcl_future_rhythm=True,
                    use_ddcl_target_aux_skip=True,
                    ddcl_target_aux_skip_dim=24,
                    mert_dim=_SMALL_MERT_DIM,
                    ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=24,
                    use_biaudio_encoder=True,
                    biaudio_layers=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(root / "ddcl_tier_c"),
                ),
            )
            trainers.train_selection(ddc_exp, device="cpu", precision="fp32")
            trainers.train_selection(ddcl_exp, device="cpu", precision="fp32")

            ddc_m, ddc_loaded, _ = models.load_selection_checkpoint(
                root / "ddc_tier_c" / "best.pt", device="cpu"
            )
            ddcl_m, ddcl_loaded, _ = models.load_selection_checkpoint(
                root / "ddcl_tier_c" / "best.pt", device="cpu"
            )
            assert isinstance(ddc_m, models.DdcSelectionModel)
            assert isinstance(ddcl_m, models.DdclSelectionModel)
            ddc_m.eval()
            ddcl_m.eval()

            val_charts = datasets.load_selection_split(ds_cfg, split="val")
            ch_gt = val_charts[0]
            n = ch_gt.n_steps
            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )

            # DDC strict causality <= 1e-6 on future labels.
            aux_gt = datasets.build_aux_features(ch_gt, ds_cfg)
            cf_gt, ct_gt, cv_gt = ch_gt.get_motif_v3_candidates(ds_cfg, top_k=8)
            prev_np = np.empty((n,), dtype=np.int64)
            prev_np[0] = constants.START_TOKEN_ID
            prev_np[1:] = ch_gt.arrow_codes[:-1]
            prev_t = torch.from_numpy(prev_np[np.newaxis])
            aux_t = torch.from_numpy(aux_gt[np.newaxis])
            cf_t = torch.from_numpy(cf_gt[np.newaxis])
            ct_t = torch.from_numpy(ct_gt[np.newaxis])
            cv_t = torch.from_numpy(cv_gt[np.newaxis])
            k = n // 2
            prev_fut = prev_t.clone()
            prev_fut[:, k:] = 7
            aux_fut = aux_t.clone()
            for sl in (
                ds_cfg.hold_state_slice,
                ds_cfg.panel_recency_slice,
                ds_cfg.motif_slice,
                ds_cfg.foot_stance_slice,
            ):
                assert sl is not None
                aux_fut[:, k:, sl[0] : sl[1]] += 3.0
            cf_fut = cf_t.clone()
            cf_fut[:, k:, :, :] += 2.0
            with torch.no_grad():
                ddc_a = ddc_m(
                    prev_t,
                    aux_t,
                    motif_cand_feats=cf_t,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                )["logits"]
                ddc_b = ddc_m(
                    prev_fut,
                    aux_fut,
                    motif_cand_feats=cf_fut,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                )["logits"]
                torch.testing.assert_close(
                    ddc_a[:, :k], ddc_b[:, :k], atol=1e-6, rtol=1e-6
                )

            # Teacher-forced vs incremental step-by-step parity <= 1e-5 for both DDC & DDCL.
            for mdl, exp_loaded in ((ddc_m, ddc_loaded), (ddcl_m, ddcl_loaded)):
                tf_logits = evaluation.predict_chart_logits(
                    mdl, ch_gt, exp_loaded, device=torch.device("cpu")
                )
                state = evaluation._init_ensemble_member_state(
                    mdl, exp_loaded, ch_gt, device=torch.device("cpu")
                )
                holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
                last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
                has_active = np.zeros((constants.N_PANELS,), dtype=bool)
                foot_st = hold_state.FootStanceState()
                inc_logits = np.zeros_like(tf_logits)
                for t in range(n):
                    inc_logits[t] = evaluation._step_ensemble_member_logits(
                        state,
                        t,
                        generated=ch_gt.arrow_codes[:t],
                        holding=holding,
                        last_active_beat=last_active,
                        has_active=has_active,
                        device=torch.device("cpu"),
                        foot_state=foot_st,
                    )
                    code_t = int(ch_gt.arrow_codes[t])
                    holding = hold_state.update_hold_state(holding, code_t)
                    last_active, has_active = hold_state.update_panel_recency_state(
                        last_active, has_active, code_t, float(ch_gt.beats[t])
                    )
                    foot_st = hold_state.update_foot_stance_state(
                        foot_st,
                        code_t,
                        float(ch_gt.beats[t]),
                        float(ch_gt.times_sec[t]),
                    )
                np.testing.assert_allclose(tf_logits, inc_logits, atol=1e-5, rtol=1e-5)

                gen_a = evaluation.generate_chart_autoregressive(
                    mdl, ch_gt, exp_loaded, device=torch.device("cpu"), greedy=True
                )
                gen_b = evaluation.generate_chart_autoregressive(
                    mdl, ch_zero, exp_loaded, device=torch.device("cpu"), greedy=True
                )
                np.testing.assert_array_equal(gen_a, gen_b)

                # K4-TTA Klein-4 equivariance on Motif v3 DDC / DDCL.
                k4_orig = evaluation.predict_chart_logits_k4_tta(
                    mdl, ch_gt, exp_loaded, device=torch.device("cpu")
                )
                ch_gt_lr = dataclasses.replace(
                    ch_gt,
                    arrow_codes=hold_state.mirror_arrow_codes(ch_gt.arrow_codes, 1),
                    hold_states=hold_state.mirror_panel_features(ch_gt.hold_states, 1),
                    panel_recency=(
                        hold_state.mirror_panel_features(ch_gt.panel_recency, 1)
                        if ch_gt.panel_recency is not None
                        else None
                    ),
                    foot_stance=(
                        hold_state.mirror_foot_stance_features(ch_gt.foot_stance, 1)
                        if ch_gt.foot_stance is not None
                        else None
                    ),
                )
                k4_lr = evaluation.predict_chart_logits_k4_tta(
                    mdl, ch_gt_lr, exp_loaded, device=torch.device("cpu")
                )
                np.testing.assert_allclose(
                    k4_orig,
                    hold_state.mirror_class_distribution(k4_lr, 1),
                    atol=1e-4,
                )

            # Heterogeneous Tier-C DDC + DDCL ensemble free-run works cleanly.
            ens_gen = evaluation.generate_chart_ensemble_autoregressive(
                [(ddc_m, ddc_loaded), (ddcl_m, ddcl_loaded)],
                [ch_zero, ch_zero],
                [0.5, 0.5],
                device=torch.device("cpu"),
                greedy=True,
                enforce_validity=True,
            )
            self.assertEqual(ens_gen.shape, (n,))

    def test_motif_v3_prev_cont_train_causality_parity_and_k4_tta(self) -> None:
        """Verify use_motif_v3_prev_cont end-to-end: (B,L,K+2,55), causality <=1e-6, parity <=1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=32,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_prev_cont=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
            )
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    use_rvq=False,
                    use_abs_pos=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    prophetnet_horizons=1,
                    history_dropout_max=0.0,
                    history_dropout_warmup_steps=1,
                    mert_dim=_SMALL_MERT_DIM,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=24,
                    use_biaudio_encoder=True,
                    biaudio_layers=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(root / "itgpt_prev_cont"),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            trained, loaded_exp, _ = models.load_selection_checkpoint(
                root / "itgpt_prev_cont" / "best.pt", device="cpu"
            )
            trained.eval()
            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            n = ch_gt.n_steps

            rng = np.random.default_rng(123)
            seq_b = datasets.sample_sequence_batch(
                val_charts, loaded_exp.dataset, rng, batch_size=2
            )
            self.assertEqual(
                seq_b["motif_cand_feats"].shape,
                (2, 32, 6, constants.MOTIF_V3_CAND_DIM),
            )
            ddcl_b = datasets.sample_ddcl_batch(
                val_charts, loaded_exp.dataset, rng, batch_size=3
            )
            self.assertEqual(
                ddcl_b["motif_cand_feats"].shape, (3, 6, constants.MOTIF_V3_CAND_DIM)
            )

            # Autoregressive causality <= 1e-6 when mutating future steps >= k.
            k = min(8, n // 2)
            prev_t = torch.from_numpy(seq_b["prev_tokens"])
            aux_t = torch.from_numpy(seq_b["aux"])
            aud_t = torch.from_numpy(seq_b["step_audio"])
            valid_m = torch.from_numpy(seq_b["valid_mask"])
            cf_t = torch.from_numpy(seq_b["motif_cand_feats"])
            ct_t = torch.from_numpy(seq_b["motif_cand_targets"])
            cv_t = torch.from_numpy(seq_b["motif_cand_valid"])
            prev_fut = prev_t.clone()
            prev_fut[:, k:] = (prev_fut[:, k:] + 7) % constants.N_ARROW_CLASSES
            cf_fut = cf_t.clone()
            cf_fut[:, k:, :, :] += 1.5
            with torch.no_grad():
                out_a = trained(
                    prev_t,
                    aux_t,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_t,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                    return_future=False,
                )["logits"]
                out_b = trained(
                    prev_fut,
                    aux_t,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_fut,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                    return_future=False,
                )["logits"]
                torch.testing.assert_close(
                    out_a[:, :k], out_b[:, :k], atol=1e-6, rtol=1e-6
                )

            # Teacher-forced vs incremental step-by-step logit parity <= 1e-5.
            tf_logits = evaluation.predict_chart_logits(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            state = evaluation._init_ensemble_member_state(
                trained, loaded_exp, ch_gt, device=torch.device("cpu")
            )
            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
            has_active = np.zeros((constants.N_PANELS,), dtype=bool)
            foot_st = hold_state.FootStanceState()
            inc_logits = np.zeros_like(tf_logits)
            for t in range(n):
                inc_logits[t] = evaluation._step_ensemble_member_logits(
                    state,
                    t,
                    generated=ch_gt.arrow_codes[:t],
                    holding=holding,
                    last_active_beat=last_active,
                    has_active=has_active,
                    device=torch.device("cpu"),
                    foot_state=foot_st,
                )
                code_t = int(ch_gt.arrow_codes[t])
                holding = hold_state.update_hold_state(holding, code_t)
                last_active, has_active = hold_state.update_panel_recency_state(
                    last_active, has_active, code_t, float(ch_gt.beats[t])
                )
                foot_st = hold_state.update_foot_stance_state(
                    foot_st, code_t, float(ch_gt.beats[t]), float(ch_gt.times_sec[t])
                )
            np.testing.assert_allclose(tf_logits, inc_logits, atol=1e-5, rtol=1e-5)

            # Free-run independence + K4-TTA equivariance.
            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            np.testing.assert_array_equal(
                evaluation.generate_chart_autoregressive(
                    trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
                ),
                evaluation.generate_chart_autoregressive(
                    trained,
                    ch_zero,
                    loaded_exp,
                    device=torch.device("cpu"),
                    greedy=True,
                ),
            )
            ch_gt_lr = dataclasses.replace(
                ch_gt,
                arrow_codes=hold_state.mirror_arrow_codes(ch_gt.arrow_codes, 1),
                hold_states=hold_state.mirror_panel_features(ch_gt.hold_states, 1),
                panel_recency=(
                    hold_state.mirror_panel_features(ch_gt.panel_recency, 1)
                    if ch_gt.panel_recency is not None
                    else None
                ),
                foot_stance=(
                    hold_state.mirror_foot_stance_features(ch_gt.foot_stance, 1)
                    if ch_gt.foot_stance is not None
                    else None
                ),
            )
            k4_orig = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            k4_lr = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt_lr, loaded_exp, device=torch.device("cpu")
            )
            np.testing.assert_allclose(
                k4_orig, hold_state.mirror_class_distribution(k4_lr, 1), atol=1e-4
            )


class OfflineKdAndSpeedupsTest(unittest.TestCase):
    def test_kd_run_config_defaults_validation_and_roundtrip(self) -> None:
        default_run = config.SelectionRunConfig()
        self.assertEqual(default_run.kd_teacher_logits_path, "")
        self.assertEqual(default_run.kd_kl_weight, 0.0)
        self.assertEqual(default_run.kd_temperature, 1.5)

        with self.assertRaises(ValueError):
            config.SelectionRunConfig(kd_kl_weight=-0.1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(kd_temperature=0.0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(kd_temperature=-1.0)

        custom = config.SelectionRunConfig(
            kd_teacher_logits_path="models/kd/teacher.npz",
            kd_kl_weight=0.5,
            kd_temperature=2.0,
        )
        reloaded = config.SelectionRunConfig.from_dict(custom.as_dict())
        self.assertEqual(reloaded.as_dict(), custom.as_dict())

    def test_kd_kl_loss_temperature_scaling_and_padding_mask(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(2, 6, constants.N_ARROW_CLASSES, requires_grad=True)
        teacher_probs = torch.softmax(
            torch.randn(2, 6, constants.N_ARROW_CLASSES), dim=-1
        )
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 6))
        targets[:, 4:] = -100  # pad last two steps
        teacher_probs[:, 4:, :] = 0.0

        # Exact zero KL when student logits match teacher distribution.
        exact_logits = torch.log(teacher_probs[:, :4, :].clamp(min=1e-12))
        zero_kl = losses.selection_kd_kl(
            exact_logits, teacher_probs[:, :4, :], targets[:, :4], temperature=1.5
        )
        self.assertAlmostEqual(float(zero_kl.item()), 0.0, places=5)

        loss_a = losses.selection_kd_kl(logits, teacher_probs, targets, temperature=1.5)
        loss_a.backward()
        assert logits.grad is not None
        grad_valid = logits.grad[:, :4, :].clone()
        grad_pad = logits.grad[:, 4:, :].clone()
        torch.testing.assert_close(
            grad_pad, torch.zeros_like(grad_pad), atol=0.0, rtol=0.0
        )

        # Mutating padded logits and padded teacher probs must NOT alter loss or valid grads.
        logits_mut = logits.detach().clone()
        logits_mut[:, 4:, :] += 25.0
        logits_mut.requires_grad_(True)
        teacher_mut = teacher_probs.clone()
        teacher_mut[:, 4:, :] = 1.0 / float(constants.N_ARROW_CLASSES)
        loss_b = losses.selection_kd_kl(
            logits_mut, teacher_mut, targets, temperature=1.5
        )
        loss_b.backward()
        assert logits_mut.grad is not None
        torch.testing.assert_close(
            loss_a.detach(), loss_b.detach(), atol=1e-7, rtol=1e-7
        )
        torch.testing.assert_close(
            logits_mut.grad[:, :4, :], grad_valid, atol=1e-7, rtol=1e-7
        )

        # Missing-chart rows (all-zero teacher_probs) produce zero loss without NaN.
        zero_teacher = torch.zeros_like(teacher_probs)
        loss_missing = losses.selection_kd_kl(
            logits.detach(), zero_teacher, targets, temperature=1.5
        )
        self.assertEqual(float(loss_missing.item()), 0.0)

        # Verify T^2 scaling matches manual KL(p_T || q_T) * T^2.
        t_val = 2.0
        z_valid = logits.detach()[:, :4, :]
        p_valid = teacher_probs[:, :4, :]
        p_t = p_valid.pow(1.0 / t_val)
        p_t = p_t / p_t.sum(dim=-1, keepdim=True)
        log_q_t = torch.log_softmax(z_valid / t_val, dim=-1)
        expected = (
            torch.sum(p_t * (torch.log(p_t.clamp(min=1e-12)) - log_q_t), dim=-1)
            * (t_val * t_val)
        ).mean()
        actual = losses.selection_kd_kl(
            z_valid, p_valid, targets[:, :4], temperature=t_val
        )
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_mirror_class_distribution_and_batch_kd_equivariance(self) -> None:
        rng = np.random.default_rng(11)
        probs = rng.dirichlet(
            np.ones(constants.N_ARROW_CLASSES, dtype=np.float64), size=8
        )
        probs = probs.astype(np.float32)

        # Strict elementwise equivariance across all 4 mirror modes and all 256 classes.
        for mode in constants.MIRROR_MODES:
            mirrored = hold_state.mirror_class_distribution(probs, mode)
            for c in range(constants.N_ARROW_CLASSES):
                c_m = int(constants.MIRROR_TABLES[mode, c])
                np.testing.assert_allclose(mirrored[:, c_m], probs[:, c], atol=1e-7)

        # Batch-level equivariance through compact top-K teacher bundle & mirror_augment.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_base = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                context_len=32,  # > 24 steps so padded tail is also verified
                batch_size=2,
                mirror_augment=True,
            )
            train_charts = datasets.load_selection_split(ds_base, split="train")
            chart = train_charts[0]
            n = chart.n_steps
            secondary = (chart.arrow_codes + 17) % constants.N_ARROW_CLASSES
            top_idx = np.zeros((n, 4), dtype=np.uint8)
            top_probs = np.zeros((n, 4), dtype=np.float16)
            top_idx[:, 0] = chart.arrow_codes.astype(np.uint8)
            top_idx[:, 1] = secondary.astype(np.uint8)
            top_idx[:, 2] = ((chart.arrow_codes + 31) % 256).astype(np.uint8)
            top_idx[:, 3] = ((chart.arrow_codes + 53) % 256).astype(np.uint8)
            top_probs[:, 0] = np.float16(0.80)
            top_probs[:, 1] = np.float16(0.12)
            top_probs[:, 2] = np.float16(0.05)
            top_probs[:, 3] = np.float16(0.02)

            bundle = datasets.TeacherKdBundle(
                charts={
                    (
                        chart.song_key,
                        chart.difficulty,
                    ): datasets.TeacherChartDistribution(
                        n_steps=n, probs=top_probs, top_k_indices=top_idx
                    )
                },
                top_k=4,
            )

            for mode in constants.MIRROR_MODES:
                ds_m = dataclasses.replace(ds_base, mirror_modes=(mode,))
                batch_seq = datasets.sample_sequence_batch(
                    train_charts,
                    ds_m,
                    np.random.default_rng(42),
                    teacher_bundle=bundle,
                )
                tp = batch_seq["teacher_probs"]
                tgt = batch_seq["targets"]
                self.assertEqual(tp.shape, (2, 32, constants.N_ARROW_CLASSES))
                # Valid positions 0..n-1 must peak at mirrored target and secondary class.
                for step_i in range(n):
                    self.assertAlmostEqual(
                        float(tp[0, step_i, int(tgt[0, step_i])]), 0.80, places=2
                    )
                    sec_m = int(constants.MIRROR_TABLES[mode, int(secondary[step_i])])
                    self.assertAlmostEqual(float(tp[0, step_i, sec_m]), 0.12, places=2)
                    self.assertAlmostEqual(float(tp[0, step_i].sum()), 1.0, places=4)
                # Padded positions n..31 must remain zero.
                np.testing.assert_array_equal(tp[:, n:, :], 0.0)

                # DDCL step batch must also permute teacher_probs identically.
                ddcl_ex = datasets.build_ddcl_step_examples(
                    chart,
                    np.arange(n, dtype=np.int64),
                    ds_m,
                    mirror_mode=mode,
                    teacher_bundle=bundle,
                )
                for step_i in range(n):
                    self.assertAlmostEqual(
                        float(
                            ddcl_ex["teacher_probs"][
                                step_i, int(ddcl_ex["targets"][step_i])
                            ]
                        ),
                        0.80,
                        places=2,
                    )

    def test_cache_selection_teacher_logits_k4_tta_and_kd_training_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            # Train two diverse teachers (DDCL + ITGPT) on synthetic dataset.
            ddcl_dir = root / "teacher_ddcl"
            itgpt_dir = root / "teacher_itgpt"
            exp_ddcl = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    ddcl_audio_steps=4,
                    batch_size=4,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(32, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    mert_dim=_SMALL_MERT_DIM,
                    ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(ddcl_dir),
                ),
            )
            exp_itgpt = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    batch_size=2,
                    use_motif_input=True,
                    motif_version=2,
                    motif_min_sim=0.5,
                    motif_top_k=3,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=16,
                    n_heads=2,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    use_rvq=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    prophetnet_horizons=1,
                    history_dropout_max=0.0,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(itgpt_dir),
                ),
            )
            ddcl_dir.mkdir(parents=True, exist_ok=True)
            itgpt_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(21)
            models.save_selection_checkpoint(
                models.build_selection_model(exp_ddcl), exp_ddcl, ddcl_dir / "best.pt"
            )
            torch.manual_seed(22)
            models.save_selection_checkpoint(
                models.build_selection_model(exp_itgpt),
                exp_itgpt,
                itgpt_dir / "best.pt",
            )

            # Verify K4-TTA is invariant to mirroring the input chart itself!
            mdl_t, exp_t, _ = models.load_selection_checkpoint(
                itgpt_dir / "best.pt", device="cpu"
            )
            tr_charts = datasets.load_selection_split(exp_t.dataset, split="train")
            ch0 = tr_charts[0]
            k4_orig = evaluation.predict_chart_logits_k4_tta(
                mdl_t, ch0, exp_t, device=torch.device("cpu")
            )
            ch0_lr = dataclasses.replace(
                ch0,
                arrow_codes=hold_state.mirror_arrow_codes(ch0.arrow_codes, 1),
                hold_states=hold_state.mirror_panel_features(ch0.hold_states, 1),
                panel_recency=(
                    hold_state.mirror_panel_features(ch0.panel_recency, 1)
                    if ch0.panel_recency is not None
                    else None
                ),
            )
            k4_lr = evaluation.predict_chart_logits_k4_tta(
                mdl_t, ch0_lr, exp_t, device=torch.device("cpu")
            )
            k4_lr_unmirrored = hold_state.mirror_class_distribution(k4_lr, 1)
            np.testing.assert_allclose(k4_orig, k4_lr_unmirrored, atol=1e-4)

            # Cache multi-teacher K4-TTA bundle in both .npz (top-K=16) and .pt (full 256).
            npz_path = root / "teacher_k4_top16.npz"
            pt_path = root / "teacher_k4_full.pt"
            npz_json = root / "cache_report.json"
            rc = cache_selection_teacher_logits.main(
                [
                    "--checkpoints",
                    str(ddcl_dir / "best.pt"),
                    str(itgpt_dir / "best.pt"),
                    "--weights",
                    "0.4",
                    "0.6",
                    "--k4_tta",
                    "--split",
                    "train",
                    "--top_k",
                    "16",
                    "--device",
                    "cpu",
                    "--output",
                    str(npz_path),
                    "--output_json",
                    str(npz_json),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(npz_path.is_file())
            self.assertTrue(npz_json.is_file())
            rep_npz = json.loads(npz_json.read_text(encoding="utf-8"))
            self.assertTrue(rep_npz["k4_tta"])
            self.assertEqual(rep_npz["top_k"], 16)
            self.assertEqual(rep_npz["n_charts"], 1)

            rep_pt = cache_selection_teacher_logits.cache_selection_teacher_logits(
                [ddcl_dir / "best.pt", itgpt_dir / "best.pt"],
                pt_path,
                weights=[0.4, 0.6],
                k4_tta=True,
                split="train",
                top_k=constants.N_ARROW_CLASSES,
                device="cpu",
            )
            self.assertEqual(rep_pt["top_k"], constants.N_ARROW_CLASSES)
            bundle_npz = datasets.load_teacher_kd_bundle(npz_path)
            bundle_pt = datasets.load_teacher_kd_bundle(pt_path)
            self.assertEqual(bundle_npz.top_k, 16)
            self.assertEqual(bundle_pt.top_k, 256)
            self.assertTrue(bundle_npz.k4_tta)
            self.assertIsNotNone(bundle_npz.get(ch0.song_key, ch0.difficulty))
            self.assertIsNotNone(bundle_pt.get(ch0.song_key, ch0.difficulty))

            # Train student ITGPT (from .npz top-K) and DDCL (from .pt full) with KD!
            stu_itgpt_dir = root / "student_itgpt_kd"
            stu_itgpt = config.SelectionExperimentConfig.from_dict(exp_itgpt.as_dict())
            stu_itgpt.run = config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=2,
                eval_every_epochs=1,
                mixed_precision=False,
                kd_teacher_logits_path=str(npz_path),
                kd_kl_weight=0.5,
                kd_temperature=1.5,
                model_output_dir=str(stu_itgpt_dir),
            )
            sum_it = trainers.train_selection(stu_itgpt, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(sum_it["best_val_loss"]))

            stu_ddcl_dir = root / "student_ddcl_kd"
            stu_ddcl = config.SelectionExperimentConfig.from_dict(exp_ddcl.as_dict())
            stu_ddcl.run = config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=2,
                eval_every_epochs=1,
                mixed_precision=False,
                kd_teacher_logits_path=str(pt_path),
                kd_kl_weight=0.5,
                kd_temperature=1.5,
                model_output_dir=str(stu_ddcl_dir),
            )
            sum_ddcl = trainers.train_selection(
                stu_ddcl, device="cpu", precision="fp32"
            )
            self.assertTrue(np.isfinite(sum_ddcl["best_val_loss"]))

            # Missing teacher path when kd_kl_weight > 0 raises ValueError.
            bad_exp = config.SelectionExperimentConfig.from_dict(exp_ddcl.as_dict())
            bad_exp.run = config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=1,
                mixed_precision=False,
                kd_kl_weight=0.2,
                kd_teacher_logits_path="",
                model_output_dir=str(root / "bad_kd"),
            )
            with self.assertRaises(ValueError):
                trainers.train_selection(bad_exp, device="cpu", precision="fp32")

    def test_vectorized_hold_recency_beats_and_motif_match_scalar_within_1e6(
        self,
    ) -> None:
        rng = np.random.default_rng(99)
        for n_steps in (0, 1, 25, 180):
            codes = rng.integers(
                0, constants.N_ARROW_CLASSES, size=n_steps, dtype=np.int64
            )
            if n_steps > 5:
                # Include out-of-range tokens and explicit hold start/release pairs.
                codes[0] = _arrow_code("2000")
                codes[2] = _arrow_code("3000")
                codes[3] = constants.START_TOKEN_ID
            beats = np.cumsum(rng.choice([0.25, 0.5, 0.75, 1.0], size=n_steps))

            # Scalar reference hold_state and panel_recency
            ref_hs = np.zeros((n_steps, constants.N_PANELS), dtype=np.float32)
            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            ref_pr = np.ones((n_steps, constants.N_PANELS), dtype=np.float32)
            last_b = np.zeros((constants.N_PANELS,), dtype=np.float64)
            has_b = np.zeros((constants.N_PANELS,), dtype=bool)
            for t in range(n_steps):
                ref_hs[t] = holding
                ref_pr[t] = hold_state.panel_recency_features(
                    last_b, has_b, float(beats[t])
                )
                holding = hold_state.update_hold_state(holding, int(codes[t]))
                last_b, has_b = hold_state.update_panel_recency_state(
                    last_b, has_b, int(codes[t]), float(beats[t])
                )

            fast_hs = hold_state.compute_causal_hold_states(codes)
            fast_pr = hold_state.compute_causal_panel_recency(codes, beats)
            np.testing.assert_allclose(fast_hs, ref_hs, atol=1e-6)
            np.testing.assert_allclose(fast_pr, ref_pr, atol=1e-6)

        # Multi-segment BPM _compute_chart_beats parity
        segs = [
            prep_models.BpmSegment(start_beat=0.0, bpm=120.0),
            prep_models.BpmSegment(start_beat=8.0, bpm=180.0),
            prep_models.BpmSegment(start_beat=20.0, bpm=96.0),
        ]
        times = np.linspace(-0.2, 25.0, 120)
        ref_beats = np.asarray(
            [ddcl_slots.time_to_beat(float(t), 0.15, segs) for t in times],
            dtype=np.float64,
        )
        fast_beats = datasets._compute_chart_beats(times, 0.15, segs)
        np.testing.assert_allclose(fast_beats, ref_beats, atol=1e-9)

        # Motif v1 & v2 vectorized sequence vs scalar motif_features_for_step across repeating MERT
        n = 160
        m_codes = rng.integers(0, constants.N_ARROW_CLASSES, size=n, dtype=np.int64)
        m_beats = np.arange(n, dtype=np.float64) * 0.5
        m_times = m_beats * 0.5
        bp = np.mod(m_beats, 1.0).astype(np.float32)
        dp = np.full(n, 0.5, dtype=np.float32)
        dp[0] = 0.0
        dn = np.full(n, 0.5, dtype=np.float32)
        dn[-1] = 0.0
        phrase = rng.normal(size=(400, 32)).astype(np.float16)
        mert = np.tile(phrase, (int(m_times[-1] * 100) // 400 + 2, 1))
        midx = motif.compute_causal_motif_index(
            mert,
            m_times,
            m_beats,
            bp,
            dp,
            dn,
            120.0,
            min_lag_beats=4.0,
            min_sim=0.5,
            top_k=5,
            fallback_min_lag_beats=2.0,
        )
        for ver in (1, 2):
            seq = motif.compute_motif_features_sequence(
                m_codes, midx, min_sim=0.5, version=ver
            )
            step_stack = np.stack(
                [
                    motif.motif_features_for_step(
                        t, m_codes, midx, min_sim=0.5, version=ver
                    )
                    for t in range(n)
                ],
                axis=0,
            )
            np.testing.assert_allclose(seq, step_stack, atol=1e-6)

    def test_eval_k4_tta_cli_and_grand3f_heterogeneous_caching(self) -> None:
        """Verify --k4_tta on eval CLIs and 4-model heterogeneous Grand3F caching."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ckpt_paths: list[pathlib.Path] = []
            # 1 & 2: Two DDCL-MERT models (analogous to D7-XL + D6 with different radii)
            for name, radius in (("d7", 3), ("d6", 2)):
                out_d = root / name
                exp_d = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=radius,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                        use_motif_input=True,
                        motif_version=2,
                        motif_min_sim=0.5,
                        motif_top_k=3,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=16,
                        lstm_layers=1,
                        convlstm_filters=(4, 8),
                        fc_dims=(32, 16),
                        fc_dropout=0.0,
                        lstm_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=1,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_d),
                    ),
                )
                out_d.mkdir(parents=True, exist_ok=True)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp_d), exp_d, out_d / "best.pt"
                )
                ckpt_paths.append(out_d / "best.pt")

            # 3: DDC model (analogous to C5v2)
            out_ddc = root / "c5"
            exp_ddc = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    batch_size=2,
                    use_motif_input=True,
                    motif_version=2,
                    motif_min_sim=0.5,
                    motif_top_k=3,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=16,
                    lstm_layers=1,
                    dropout_rate=0.0,
                    use_ddc_aux_head_skip=True,
                    ddc_aux_head_skip_dim=16,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_ddc),
                ),
            )
            out_ddc.mkdir(parents=True, exist_ok=True)
            models.save_selection_checkpoint(
                models.build_selection_model(exp_ddc), exp_ddc, out_ddc / "best.pt"
            )
            ckpt_paths.append(out_ddc / "best.pt")

            # 4: ITGPT model (analogous to I3)
            out_it = root / "i3"
            exp_it = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    batch_size=2,
                    use_motif_input=True,
                    motif_version=2,
                    motif_min_sim=0.5,
                    motif_top_k=3,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=16,
                    n_heads=2,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    use_rvq=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    prophetnet_horizons=1,
                    history_dropout_max=0.0,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_it),
                ),
            )
            out_it.mkdir(parents=True, exist_ok=True)
            models.save_selection_checkpoint(
                models.build_selection_model(exp_it), exp_it, out_it / "best.pt"
            )
            ckpt_paths.append(out_it / "best.pt")

            # Single-model eval CLI: default has no k4_tta, --k4_tta populates report["k4_tta"].
            eval_base_json = root / "eval_base.json"
            eval_k4_json = root / "eval_k4.json"
            self.assertEqual(
                selection_eval.main(
                    [
                        "--checkpoint",
                        str(ckpt_paths[0]),
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--output_json",
                        str(eval_base_json),
                    ]
                ),
                0,
            )
            rep_base = json.loads(eval_base_json.read_text(encoding="utf-8"))
            self.assertNotIn("k4_tta", rep_base)

            self.assertEqual(
                selection_eval.main(
                    [
                        "--checkpoint",
                        str(ckpt_paths[0]),
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--k4_tta",
                        "--output_json",
                        str(eval_k4_json),
                    ]
                ),
                0,
            )
            rep_k4 = json.loads(eval_k4_json.read_text(encoding="utf-8"))
            self.assertIn("k4_tta", rep_k4)
            self.assertEqual(rep_k4["eval"]["micro"], rep_base["eval"]["micro"])
            self.assertEqual(rep_k4["k4_tta"]["micro"]["n_steps"], 24)

            # Ensemble eval CLI: default has no k4_tta, --k4_tta populates report["k4_tta"].
            ens_base_json = root / "ens_base.json"
            ens_k4_json = root / "ens_k4.json"
            ens_args = [
                "--checkpoints",
                *[str(p) for p in ckpt_paths],
                "--weights",
                "0.35",
                "0.25",
                "0.20",
                "0.20",
                "--split",
                "val",
                "--device",
                "cpu",
                "--skip_freerun",
            ]
            self.assertEqual(
                eval_selection_ensemble.main(
                    [*ens_args, "--output_json", str(ens_base_json)]
                ),
                0,
            )
            rep_ens_base = json.loads(ens_base_json.read_text(encoding="utf-8"))
            self.assertNotIn("k4_tta", rep_ens_base)

            self.assertEqual(
                eval_selection_ensemble.main(
                    [*ens_args, "--k4_tta", "--output_json", str(ens_k4_json)]
                ),
                0,
            )
            rep_ens_k4 = json.loads(ens_k4_json.read_text(encoding="utf-8"))
            self.assertIn("k4_tta", rep_ens_k4)
            self.assertEqual(
                rep_ens_k4["model_types"],
                ["ddcl_convlstm", "ddcl_convlstm", "ddc_lstm", "itgpt_transformer"],
            )
            self.assertEqual(rep_ens_k4["k4_tta"]["micro"]["n_steps"], 24)

            # 4-model heterogeneous Grand3F caching with --k4_tta --top_k 32.
            grand_npz = root / "grand3f_k4_top32.npz"
            rc = cache_selection_teacher_logits.main(
                [
                    "--checkpoints",
                    *[str(p) for p in ckpt_paths],
                    "--weights",
                    "0.35",
                    "0.25",
                    "0.20",
                    "0.20",
                    "--k4_tta",
                    "--split",
                    "train",
                    "--top_k",
                    "32",
                    "--device",
                    "cpu",
                    "--output",
                    str(grand_npz),
                ]
            )
            self.assertEqual(rc, 0)
            bundle = datasets.load_teacher_kd_bundle(grand_npz)
            self.assertEqual(bundle.top_k, 32)
            self.assertTrue(bundle.k4_tta)
            entry = bundle.get("pack/song_train", "hard")
            assert entry is not None
            self.assertEqual(entry.n_steps, 24)
            self.assertEqual(entry.probs.shape, (24, 32))


class TierDSpeedupsAndMetaRouterTest(unittest.TestCase):
    def test_mert_load_avoids_mmap_for_float32_and_3d_cast(self) -> None:
        """float32 2D and 3D .mert.npy caches load sequentially when casting to float16."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "final_data"
            root.mkdir()
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=32
            )
            train_npy = root / "pack" / "song_train" / "song_train.mert.npy"
            val_npy = root / "pack" / "song_val" / "song_val.mert.npy"
            train_expected = np.load(train_npy).astype(np.float16)

            # Overwrite val with a 3D (frames, layers, dim) float32 array.
            val_3d = np.stack(
                [np.load(val_npy), np.load(val_npy) * 0.5], axis=1
            ).astype(np.float32)
            np.save(val_npy, val_3d)
            val_expected = val_3d.mean(axis=1).astype(np.float16)

            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                audio_cache_dtype="float16",
                lazy_audio_cache_size=4,
            )
            train_charts = datasets.load_selection_split(ds_cfg, split="train")
            val_charts = datasets.load_selection_split(ds_cfg, split="val")

            aud_train = train_charts[0].load_song_audio()
            aud_val = val_charts[0].load_song_audio()
            assert aud_train is not None and aud_val is not None
            self.assertNotIsInstance(aud_train, np.memmap)
            self.assertNotIsInstance(aud_val, np.memmap)
            self.assertEqual(aud_train.dtype, np.float16)
            self.assertEqual(aud_val.dtype, np.float16)
            self.assertEqual(aud_train.ndim, 2)
            self.assertEqual(aud_val.ndim, 2)
            self.assertFalse(aud_train.flags.writeable)
            self.assertFalse(aud_val.flags.writeable)
            np.testing.assert_array_equal(aud_train, train_expected)
            np.testing.assert_allclose(aud_val, val_expected, atol=1e-2)

    def test_ddcl_pre_pooled_mert_exact_parity_and_freerun(self) -> None:
        """Pre-pooled (2, D) DDCL MERT matches unpooled (2*R+1, D) within <= 1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=32
            )
            out_dir = root / "ddcl_mert_pool"
            exp_f32 = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=7,
                    context_len=16,
                    ddcl_audio_steps=4,
                    batch_size=4,
                    audio_cache_dtype="float32",
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(16, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    mert_dim=32,
                    ddcl_mert_hidden_dim=16,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_dir),
                ),
            )
            trainers.train_selection(exp_f32, device="cpu", precision="fp32")
            model, _, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            model.eval()
            val_charts = datasets.load_selection_split(exp_f32.dataset, split="val")
            chart = val_charts[0]

            # 1. sample_ddcl_batch parity (clean & shuffled grounding).
            rng_p = np.random.default_rng(7)
            rng_u = np.random.default_rng(7)
            b_pooled = datasets.sample_ddcl_batch(
                val_charts, exp_f32.dataset, rng_p, pool_ddcl_mert=True
            )
            b_unpooled = datasets.sample_ddcl_batch(
                val_charts,
                exp_f32.dataset,
                rng_u,
                pool_ddcl_mert=False,
            )
            self.assertEqual(b_pooled["past_audio"].shape, (4, 4, 2, 32))
            self.assertEqual(b_pooled["future_audio"].shape, (4, 4, 2, 32))
            self.assertEqual(b_unpooled["past_audio"].shape, (4, 4, 15, 32))
            self.assertEqual(b_unpooled["future_audio"].shape, (4, 4, 15, 32))

            def _run_ddcl(b: dict[str, np.ndarray]) -> torch.Tensor:
                with torch.no_grad():
                    return model(
                        torch.from_numpy(b["prev_tokens"]),
                        torch.from_numpy(b["aux"]),
                        past_audio=torch.from_numpy(b["past_audio"]),
                        future_audio=torch.from_numpy(b["future_audio"]),
                    )["logits"]

            logits_b_p = _run_ddcl(b_pooled)
            logits_b_u = _run_ddcl(b_unpooled)
            diff_batch = (logits_b_p - logits_b_u).abs().max().item()
            self.assertLessEqual(diff_batch, 1e-5)

            # 2. build_ddcl_step_examples parity under audio_corruption="shuffle" + full chart.
            indices = np.arange(chart.n_steps, dtype=np.int64)
            ex_p = datasets.build_ddcl_step_examples(
                chart,
                indices,
                exp_f32.dataset,
                audio_corruption="shuffle",
                corruption_seed=42,
                pool_ddcl_mert=True,
            )
            ex_u = datasets.build_ddcl_step_examples(
                chart,
                indices,
                exp_f32.dataset,
                audio_corruption="shuffle",
                corruption_seed=42,
                pool_ddcl_mert=False,
            )
            logits_p = _run_ddcl(ex_p)
            logits_u = _run_ddcl(ex_u)
            self.assertLessEqual((logits_p - logits_u).abs().max().item(), 1e-5)

            # 3. evaluate_selection_charts uses pooled windows seamlessly.
            rep_eval = evaluation.evaluate_selection_charts(
                model, val_charts, exp_f32, device=torch.device("cpu")
            )
            ex_clean_u = datasets.build_ddcl_step_examples(
                chart, indices, exp_f32.dataset, pool_ddcl_mert=False
            )
            logits_clean_u = _run_ddcl(ex_clean_u)
            loss_u = torch.nn.functional.cross_entropy(
                logits_clean_u, torch.from_numpy(ex_clean_u["targets"])
            ).item()
            self.assertAlmostEqual(rep_eval["micro"]["loss"], loss_u, places=5)

            # 4. Autoregressive generation works and produces finite output.
            gen = evaluation.generate_chart_autoregressive(
                model, chart, exp_f32, device=torch.device("cpu"), greedy=True
            )
            self.assertEqual(gen.shape, (chart.n_steps,))

            # 5. float16 cache dtype preserves float16 and stays close to unpooled.
            ds_f16 = dataclasses.replace(exp_f32.dataset, audio_cache_dtype="float16")
            charts_f16 = datasets.load_selection_split(ds_f16, split="val")
            b16_p = datasets.build_ddcl_step_examples(
                charts_f16[0], indices[:4], ds_f16, pool_ddcl_mert=True
            )
            b16_u = datasets.build_ddcl_step_examples(
                charts_f16[0], indices[:4], ds_f16, pool_ddcl_mert=False
            )
            self.assertEqual(b16_p["past_audio"].dtype, np.float16)
            self.assertEqual(b16_p["future_audio"].dtype, np.float16)
            self.assertEqual(b16_p["past_audio"].shape, (4, 4, 2, 32))
            l16_p = _run_ddcl(b16_p)
            l16_u = _run_ddcl(b16_u)
            self.assertLessEqual((l16_p - l16_u).abs().max().item(), 1e-3)

    def test_eval_selection_ensemble_oof_meta_router(self) -> None:
        """eval_selection_ensemble --oof_meta_router runs song-grouped OOF CV."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=32
            )
            # Duplicate song_val into song_val_2 so val split has 2 distinct song_keys.
            val_dir_2 = root / "pack" / "song_val_2"
            shutil.copytree(root / "pack" / "song_val", val_dir_2)
            for fname in (
                "song_val.chart.json",
                "song_val.ddc_mel.npy",
                "song_val.mert.npy",
                "song_val.ogg",
            ):
                (val_dir_2 / fname).rename(
                    val_dir_2 / fname.replace("song_val", "song_val_2")
                )
            chart_json_path = val_dir_2 / "song_val_2.chart.json"
            chart_payload = json.loads(chart_json_path.read_text(encoding="utf-8"))
            chart_payload["normalized_id"] = "song_val_2"
            chart_payload["source_pack_relpath"] = "pack/song_val_2"
            chart_payload["audio_filename"] = "song_val_2.ogg"
            chart_payload["audio_resolved_relpath"] = "pack/song_val_2/song_val_2.ogg"
            chart_json_path.write_text(json.dumps(chart_payload), encoding="utf-8")

            idx_payload = json.loads(idx_path.read_text(encoding="utf-8"))
            val_entry = dict(idx_payload["entries"][1])
            val_entry.update(
                {
                    "normalized_id": "song_val_2",
                    "output_relpath": "pack/song_val_2",
                    "chart_relpath": "pack/song_val_2/song_val_2.chart.json",
                    "audio_relpath": "pack/song_val_2/song_val_2.ogg",
                }
            )
            idx_payload["entries"].append(val_entry)
            idx_path.write_text(json.dumps(idx_payload), encoding="utf-8")

            ckpt_paths: list[pathlib.Path] = []
            for idx_m, mtype in enumerate(
                (constants.MODEL_TYPE_DDCL, constants.MODEL_TYPE_DDC)
            ):
                out_dir = root / f"ckpt_{idx_m}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=3,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=mtype,
                        lstm_units=16,
                        lstm_layers=1,
                        convlstm_filters=(4, 8),
                        fc_dims=(16, 16),
                        fc_dropout=0.0,
                        lstm_dropout=0.0,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        mert_dim=32,
                        ddcl_mert_hidden_dim=16,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=10 + idx_m,
                    ),
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, out_dir / "best.pt"
                )
                ckpt_paths.append(out_dir / "best.pt")

            base_json = root / "ens_base.json"
            router_json = root / "ens_router.json"
            k4_router_json = root / "ens_k4_router.json"
            base_args = [
                "--checkpoints",
                str(ckpt_paths[0]),
                str(ckpt_paths[1]),
                "--weights",
                "0.6",
                "0.4",
                "--logits_cache_dir",
                str(root / "lcache"),
                "--split",
                "val",
                "--device",
                "cpu",
                "--skip_freerun",
            ]
            self.assertEqual(
                eval_selection_ensemble.main(
                    [*base_args, "--output_json", str(base_json)]
                ),
                0,
            )
            rep_base = json.loads(base_json.read_text(encoding="utf-8"))
            self.assertNotIn("oof_meta_router", rep_base)
            self.assertNotIn("k4_tta_oof_meta_router", rep_base)

            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        *base_args,
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "2",
                        "--meta_router_l2",
                        "0.01",
                        "--output_json",
                        str(router_json),
                    ]
                ),
                0,
            )
            rep_router = json.loads(router_json.read_text(encoding="utf-8"))
            self.assertIn("oof_meta_router", rep_router)
            router = rep_router["oof_meta_router"]
            self.assertEqual(router["n_songs"], 2)
            self.assertEqual(router["n_folds"], 2)
            self.assertEqual(router["by_difficulty"]["hard"]["n_charts"], 2)
            self.assertEqual(router["micro"]["n_steps"], 48)
            self.assertTrue(np.isfinite(router["micro"]["loss"]))
            self.assertFalse(router["rich_features"])
            self.assertFalse(router["temp_scale"])
            self.assertNotIn("fold_temperatures", router)

            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        *base_args,
                        "--k4_tta",
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "2",
                        "--output_json",
                        str(k4_router_json),
                    ]
                ),
                0,
            )
            rep_k4_router = json.loads(k4_router_json.read_text(encoding="utf-8"))
            self.assertIn("oof_meta_router", rep_k4_router)
            self.assertIn("k4_tta_oof_meta_router", rep_k4_router)
            self.assertEqual(rep_k4_router["k4_tta_oof_meta_router"]["n_songs"], 2)
            self.assertEqual(
                rep_k4_router["k4_tta_oof_meta_router"]["micro"]["n_steps"], 48
            )

            # Verify --meta_router_rich_features + --meta_router_temp_scale on probs & logits.
            rich_probs_json = root / "ens_rich_probs.json"
            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        *base_args,
                        "--blend_mode",
                        "probs",
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "2",
                        "--meta_router_rich_features",
                        "--meta_router_temp_scale",
                        "--output_json",
                        str(rich_probs_json),
                    ]
                ),
                0,
            )
            rep_rich_probs = json.loads(rich_probs_json.read_text(encoding="utf-8"))
            r_probs = rep_rich_probs["oof_meta_router"]
            self.assertTrue(r_probs["rich_features"])
            self.assertTrue(r_probs["temp_scale"])
            self.assertEqual(r_probs["blend_mode"], "probs")
            self.assertEqual(len(r_probs["fold_temperatures"]), 2)
            for temps in r_probs["fold_temperatures"]:
                self.assertEqual(len(temps), 2)
                self.assertTrue(all(0.5 <= t <= 2.5 for t in temps))
            self.assertEqual(r_probs["micro"]["n_steps"], 48)
            self.assertTrue(np.isfinite(r_probs["micro"]["loss"]))

            rich_logits_json = root / "ens_rich_logits.json"
            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        *base_args,
                        "--blend_mode",
                        "logits",
                        "--k4_tta",
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "2",
                        "--meta_router_rich_features",
                        "--meta_router_temp_scale",
                        "--output_json",
                        str(rich_logits_json),
                    ]
                ),
                0,
            )
            rep_rich_logits = json.loads(rich_logits_json.read_text(encoding="utf-8"))
            for key in ("oof_meta_router", "k4_tta_oof_meta_router"):
                self.assertIn(key, rep_rich_logits)
                rk = rep_rich_logits[key]
                self.assertTrue(rk["rich_features"])
                self.assertTrue(rk["temp_scale"])
                self.assertEqual(rk["blend_mode"], "logits")
                self.assertEqual(len(rk["fold_temperatures"]), 2)
                self.assertEqual(rk["micro"]["n_steps"], 48)
                self.assertTrue(np.isfinite(rk["micro"]["loss"]))

            # Direct shape & finiteness check on base vs rich feature builders.
            val_charts = datasets.load_selection_split(
                config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                ),
                split="val",
            )
            uniform_p = np.full(
                (val_charts[0].n_steps, constants.N_ARROW_CLASSES),
                1.0 / constants.N_ARROW_CLASSES,
                dtype=np.float32,
            )
            f_base = eval_selection_ensemble._build_meta_router_features(
                val_charts[0], [uniform_p, uniform_p], rich_features=False
            )
            f_rich = eval_selection_ensemble._build_meta_router_features(
                val_charts[0],
                [uniform_p, uniform_p],
                rich_features=True,
                dataset_config=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                ),
            )
            self.assertEqual(f_base.shape, (24, 11))
            self.assertEqual(f_rich.shape, (24, 65))
            self.assertTrue(np.all(np.isfinite(f_rich)))


class DdcStepMertTest(unittest.TestCase):
    def test_config_defaults_validation_and_legacy_ddc_unchanged(self) -> None:
        """Default use_ddc_step_mert=False preserves legacy DDC & MERT validation."""
        mc_def = config.SelectionModelConfig()
        self.assertFalse(mc_def.use_ddc_step_mert)
        self.assertEqual(mc_def.ddc_step_mert_dim, 128)
        self.assertAlmostEqual(mc_def.ddc_step_mert_dropout, 0.3)

        with self.assertRaises(ValueError):
            config.SelectionModelConfig(use_ddc_step_mert=True, ddc_step_mert_dim=0)
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                use_ddc_step_mert=True, ddc_step_mert_dropout=1.0
            )
        with self.assertRaises(ValueError):
            config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path="idx.json", audio_feature_type="none"
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC, use_ddc_step_mert=True
                ),
                run=config.SelectionRunConfig(),
            )
        with self.assertRaises(ValueError):
            config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path="idx.json", audio_feature_type="mel"
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC, use_ddc_step_mert=True
                ),
                run=config.SelectionRunConfig(),
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            legacy_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=2,
                    context_len=16,
                    batch_size=2,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=32,
                    lstm_layers=2,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                ),
            )
            legacy_mdl = models.build_selection_model(legacy_exp)
            assert isinstance(legacy_mdl, models.DdcSelectionModel)
            self.assertFalse(legacy_mdl.use_ddc_step_mert)
            self.assertIsNone(legacy_mdl.step_mert_norm)
            val_charts = datasets.load_selection_split(legacy_exp.dataset, split="val")
            rng = np.random.default_rng(11)
            batch_no_aud = datasets.sample_sequence_batch(
                val_charts,
                legacy_exp.dataset,
                rng,
                batch_size=2,
                include_step_audio=False,
            )
            self.assertNotIn("step_audio", batch_no_aud)
            out_legacy = legacy_mdl(
                torch.from_numpy(batch_no_aud["prev_tokens"]),
                torch.from_numpy(batch_no_aud["aux"]),
            )
            self.assertEqual(
                out_legacy["logits"].shape, (2, 16, constants.N_ARROW_CLASSES)
            )

            # Roundtrip with use_ddc_step_mert=True
            cfg_path = root / "ddc_mert.json"
            mert_exp = config.SelectionExperimentConfig(
                dataset=legacy_exp.dataset,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=32,
                    lstm_layers=2,
                    mert_dim=_SMALL_MERT_DIM,
                    use_ddc_step_mert=True,
                    ddc_step_mert_dim=24,
                    ddc_step_mert_dropout=0.2,
                ),
                run=legacy_exp.run,
            )
            mert_exp.to_json(cfg_path)
            loaded = config.SelectionExperimentConfig.from_json(cfg_path)
            self.assertTrue(loaded.model.use_ddc_step_mert)
            self.assertEqual(loaded.model.ddc_step_mert_dim, 24)
            self.assertAlmostEqual(loaded.model.ddc_step_mert_dropout, 0.2)

    def test_ddc_step_mert_biaudio_motif_v3_prev_cont_causality_parity_k4_and_grounding(
        self,
    ) -> None:
        """Verify DDC step MERT + BiAudio + Motif v3 prev_cont causality, parity, K4, grounding."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "ddc_step_mert"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=32,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_difficulty_input=True,
                    use_density_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=3,
                    motif_min_lag_beats=1.0,
                    motif_min_sim=0.0,
                    motif_top_k=4,
                    motif_fallback_min_lag_beats=0.5,
                    use_motif_v3_prev_cont=True,
                    use_foot_stance_input=True,
                    use_sustain_to_next_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=32,
                    lstm_layers=2,
                    dropout_rate=0.0,
                    use_ddc_aux_head_skip=True,
                    ddc_aux_head_skip_dim=24,
                    mert_dim=_SMALL_MERT_DIM,
                    use_ddc_step_mert=True,
                    ddc_step_mert_dim=24,
                    ddc_step_mert_dropout=0.0,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=24,
                    use_biaudio_encoder=True,
                    biaudio_layers=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))

            trained, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            assert isinstance(trained, models.DdcSelectionModel)
            self.assertTrue(trained.use_ddc_step_mert)
            self.assertIsNotNone(trained.biaudio_encoder)
            trained.eval()

            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            n = ch_gt.n_steps

            # sample_sequence_batch with pool_step_mert=True gathers compact (B, L, 2, D).
            rng = np.random.default_rng(77)
            seq_b = datasets.sample_sequence_batch(
                val_charts,
                loaded_exp.dataset,
                rng,
                batch_size=2,
                include_step_audio=True,
                pool_step_mert=True,
            )
            self.assertEqual(seq_b["step_audio"].shape, (2, 32, 2, _SMALL_MERT_DIM))
            self.assertEqual(
                seq_b["motif_cand_feats"].shape,
                (2, 32, 6, constants.MOTIF_V3_CAND_DIM),
            )

            # (a) Strict <= 1e-6 arrow/foot/motif causality across future steps >= k.
            k = min(8, n // 2)
            prev_t = torch.from_numpy(seq_b["prev_tokens"])
            aux_t = torch.from_numpy(seq_b["aux"])
            aud_t = torch.from_numpy(seq_b["step_audio"]).float()
            valid_m = torch.from_numpy(seq_b["valid_mask"])
            cf_t = torch.from_numpy(seq_b["motif_cand_feats"])
            ct_t = torch.from_numpy(seq_b["motif_cand_targets"])
            cv_t = torch.from_numpy(seq_b["motif_cand_valid"])

            prev_fut = prev_t.clone()
            prev_fut[:, k:] = (prev_fut[:, k:] + 9) % constants.N_ARROW_CLASSES
            aux_fut = aux_t.clone()
            if loaded_exp.dataset.foot_stance_slice is not None:
                f_lo, f_hi = loaded_exp.dataset.foot_stance_slice
                aux_fut[:, k:, f_lo:f_hi] += 1.0
            cf_fut = cf_t.clone()
            cf_fut[:, k:, :, :] += 1.5
            with torch.no_grad():
                out_a = trained(
                    prev_t,
                    aux_t,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_t,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                )["logits"]
                out_b = trained(
                    prev_fut,
                    aux_fut,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_fut,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                )["logits"]
                torch.testing.assert_close(
                    out_a[:, :k], out_b[:, :k], atol=1e-6, rtol=1e-6
                )

            # (b) <= 1e-5 teacher-forced vs incremental parity & free-run independence.
            tf_logits = evaluation.predict_chart_logits(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            state = evaluation._init_ensemble_member_state(
                trained, loaded_exp, ch_gt, device=torch.device("cpu")
            )
            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
            has_active = np.zeros((constants.N_PANELS,), dtype=bool)
            foot_st = hold_state.FootStanceState()
            inc_logits = np.zeros_like(tf_logits)
            for t in range(n):
                inc_logits[t] = evaluation._step_ensemble_member_logits(
                    state,
                    t,
                    generated=ch_gt.arrow_codes[:t],
                    holding=holding,
                    last_active_beat=last_active,
                    has_active=has_active,
                    device=torch.device("cpu"),
                    foot_state=foot_st,
                )
                code_t = int(ch_gt.arrow_codes[t])
                holding = hold_state.update_hold_state(holding, code_t)
                last_active, has_active = hold_state.update_panel_recency_state(
                    last_active, has_active, code_t, float(ch_gt.beats[t])
                )
                foot_st = hold_state.update_foot_stance_state(
                    foot_st, code_t, float(ch_gt.beats[t]), float(ch_gt.times_sec[t])
                )
            np.testing.assert_allclose(tf_logits, inc_logits, atol=1e-5, rtol=1e-5)

            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            np.testing.assert_array_equal(
                evaluation.generate_chart_autoregressive(
                    trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
                ),
                evaluation.generate_chart_autoregressive(
                    trained,
                    ch_zero,
                    loaded_exp,
                    device=torch.device("cpu"),
                    greedy=True,
                ),
            )

            # (c) K4-TTA Klein-4 equivariance (atol=1e-4).
            ch_gt_lr = dataclasses.replace(
                ch_gt,
                arrow_codes=hold_state.mirror_arrow_codes(ch_gt.arrow_codes, 1),
                hold_states=hold_state.mirror_panel_features(ch_gt.hold_states, 1),
                panel_recency=(
                    hold_state.mirror_panel_features(ch_gt.panel_recency, 1)
                    if ch_gt.panel_recency is not None
                    else None
                ),
                foot_stance=(
                    hold_state.mirror_foot_stance_features(ch_gt.foot_stance, 1)
                    if ch_gt.foot_stance is not None
                    else None
                ),
            )
            k4_orig = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            k4_lr = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt_lr, loaded_exp, device=torch.device("cpu")
            )
            np.testing.assert_allclose(
                k4_orig, hold_state.mirror_class_distribution(k4_lr, 1), atol=1e-4
            )

            # (d) audio_corruption="shuffle" and "zeros" change logits (not audio-blind).
            shuf_logits = evaluation.predict_chart_logits(
                trained,
                ch_gt,
                loaded_exp,
                device=torch.device("cpu"),
                audio_corruption=constants.GROUNDING_SHUFFLE,
                corruption_seed=5,
            )
            zero_logits = evaluation.predict_chart_logits(
                trained,
                ch_gt,
                loaded_exp,
                device=torch.device("cpu"),
                audio_corruption=constants.GROUNDING_ZEROS,
            )
            self.assertGreater(float(np.max(np.abs(tf_logits - shuf_logits))), 1e-4)
            self.assertGreater(float(np.max(np.abs(tf_logits - zero_logits))), 1e-4)

    def test_ddcl_biaudio_encoder_causality_shape_and_forward_parity(self) -> None:
        """Verify DdclSelectionModel use_biaudio_encoder: shapes, <=1e-6 causality, <=1e-5 parity."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=2,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_fallback_min_lag_beats=0.5,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
            )
            base_mc = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                fc_dims=(16, 16),
                fc_dropout=0.0,
                lstm_dropout=0.0,
                mert_dim=_SMALL_MERT_DIM,
                ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                use_biaudio_encoder=False,
            )
            base_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg, model=base_mc, run=config.SelectionRunConfig()
            )
            base_mdl = models.build_selection_model(base_exp)
            assert isinstance(base_mdl, models.DdclSelectionModel)
            self.assertFalse(base_mdl.use_biaudio_encoder)
            self.assertIsNone(base_mdl.biaudio_encoder)

            bi_mc = dataclasses.replace(
                base_mc, use_biaudio_encoder=True, biaudio_layers=2
            )
            bi_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=bi_mc,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(root / "ddcl_biaudio"),
                ),
            )
            trainers.train_selection(bi_exp, device="cpu", precision="fp32")
            bi_mdl, loaded_exp, _ = models.load_selection_checkpoint(
                root / "ddcl_biaudio" / "best.pt", device="cpu"
            )
            assert isinstance(bi_mdl, models.DdclSelectionModel)
            self.assertTrue(bi_mdl.use_biaudio_encoder)
            assert bi_mdl.biaudio_encoder is not None
            self.assertEqual(len(bi_mdl.biaudio_encoder.blocks), 2)
            self.assertEqual(
                bi_mdl.biaudio_encoder.audio_aux_dim, len(ds_cfg.audio_aux_indices)
            )
            bi_mdl.eval()

            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            n = ch_gt.n_steps
            batch = datasets.build_ddcl_step_examples(
                ch_gt, np.arange(n, dtype=np.int64), loaded_exp.dataset
            )
            prev_t = torch.from_numpy(batch["prev_tokens"])
            aux_t = torch.from_numpy(batch["aux"])
            past_t = torch.from_numpy(batch["past_audio"]).float()
            fut_t = torch.from_numpy(batch["future_audio"]).float()
            valid_m = prev_t != constants.BLANK_TOKEN_ID

            with torch.no_grad():
                direct_out = bi_mdl(
                    prev_t, aux_t, past_audio=past_t, future_audio=fut_t
                )["logits"]
                self.assertEqual(direct_out.shape, (n, constants.N_ARROW_CLASSES))

                # 1. BiAudio encoder strictly ignores all label-derived aux slices (<= 1e-6).
                aux_mut = aux_t.clone()
                for sl in (
                    loaded_exp.dataset.hold_state_slice,
                    loaded_exp.dataset.panel_recency_slice,
                    loaded_exp.dataset.motif_slice,
                    loaded_exp.dataset.foot_stance_slice,
                ):
                    assert sl is not None
                    aux_mut[:, :, sl[0] : sl[1]] += 5.0
                bi_a = bi_mdl.encode_biaudio_context(aux_t, valid_mask=valid_m)
                bi_b = bi_mdl.encode_biaudio_context(aux_mut, valid_mask=valid_m)
                self.assertEqual(bi_a.shape, (n, loaded_exp.dataset.context_len, 64))
                torch.testing.assert_close(bi_a, bi_b, atol=1e-6, rtol=1e-6)

            # 2. Strict <= 1e-6 future-arrow causality on chart predictions up to step k.
            k = n // 2
            fut_codes = ch_gt.arrow_codes.copy()
            fut_codes[k:] = (fut_codes[k:] + 13) % constants.N_ARROW_CLASSES
            ch_fut = dataclasses.replace(
                ch_gt,
                arrow_codes=fut_codes,
                hold_states=hold_state.compute_causal_hold_states(fut_codes),
                panel_recency=hold_state.compute_causal_panel_recency(
                    fut_codes, ch_gt.beats
                ),
                foot_stance=hold_state.compute_causal_foot_stance(
                    fut_codes, ch_gt.beats, ch_gt.times_sec
                ),
            )
            tf_orig = evaluation.predict_chart_logits(
                bi_mdl, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            tf_fut = evaluation.predict_chart_logits(
                bi_mdl, ch_fut, loaded_exp, device=torch.device("cpu")
            )
            np.testing.assert_allclose(tf_orig[: k + 1], tf_fut[: k + 1], atol=1e-6)

            # 3. Direct batched forward == predict_chart_logits == incremental step-by-step (<= 1e-5).
            np.testing.assert_allclose(
                direct_out.numpy(), tf_orig, atol=1e-5, rtol=1e-5
            )
            state = evaluation._init_ensemble_member_state(
                bi_mdl, loaded_exp, ch_gt, device=torch.device("cpu")
            )
            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
            has_active = np.zeros((constants.N_PANELS,), dtype=bool)
            foot_st = hold_state.FootStanceState()
            inc_logits = np.zeros_like(tf_orig)
            for t in range(n):
                inc_logits[t] = evaluation._step_ensemble_member_logits(
                    state,
                    t,
                    generated=ch_gt.arrow_codes[:t],
                    holding=holding,
                    last_active_beat=last_active,
                    has_active=has_active,
                    device=torch.device("cpu"),
                    foot_state=foot_st,
                )
                code_t = int(ch_gt.arrow_codes[t])
                holding = hold_state.update_hold_state(holding, code_t)
                last_active, has_active = hold_state.update_panel_recency_state(
                    last_active, has_active, code_t, float(ch_gt.beats[t])
                )
                foot_st = hold_state.update_foot_stance_state(
                    foot_st, code_t, float(ch_gt.beats[t]), float(ch_gt.times_sec[t])
                )
            np.testing.assert_allclose(tf_orig, inc_logits, atol=1e-5, rtol=1e-5)

    def test_ddcl_mert_pooled_cache_parity_and_motif_v3_prewarm(self) -> None:
        """Verify pre-pooled MERT chart cache parity <=1e-5, mirror invariance, and Motif-v3 prewarm."""
        default_cap = (
            inspect.signature(datasets.precompute_selection_aux)
            .parameters["max_aux_cache_bytes"]
            .default
        )
        self.assertGreaterEqual(int(default_cap), 2 * 1024 * 1024 * 1024)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_v3_f16 = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_cache_dtype="float16",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_prev_cont=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
            )
            self.assertEqual(ds_v3_f16.aux_dim, 125)
            charts_f16 = datasets.load_selection_split(ds_v3_f16, split="train")
            ch = charts_f16[0]

            # Count song audio loads to confirm zero redundant MERT reloads after prewarm.
            orig_loader = ch._song_audio_loader
            assert orig_loader is not None
            load_calls = 0

            def _counting_loader() -> np.ndarray:
                nonlocal load_calls
                load_calls += 1
                return orig_loader()

            ch._song_audio_loader = _counting_loader

            datasets.precompute_selection_aux(
                [ch],
                ds_v3_f16,
                include_motif_v3=True,
                motif_v3_top_k=4,
                include_ddcl_mert_pooled=True,
            )
            self.assertEqual(len(ch._aux_cache), 4)
            self.assertEqual(len(ch._motif_v3_cand_cache), 4)
            self.assertIsNotNone(ch._mert_accent_cache)
            self.assertIsNotNone(ch._sustain_to_next_cache)
            self.assertIsNotNone(ch._motif_index_cache)
            self.assertIsNotNone(ch._ddcl_mert_pooled_cache)
            assert ch._ddcl_mert_pooled_cache is not None
            self.assertEqual(ch._ddcl_mert_pooled_cache[0], 3)
            self.assertEqual(ch._ddcl_mert_pooled_cache[1].dtype, np.float16)
            self.assertEqual(
                ch._ddcl_mert_pooled_cache[1].shape, (ch.n_steps, 2, _SMALL_MERT_DIM)
            )
            loads_after_prewarm = load_calls
            self.assertGreaterEqual(loads_after_prewarm, 1)

            # Warm batches across all 4 mirror modes must hit cache with 0 audio loads.
            step_idx = np.array([0, 1, ch.n_steps - 2, ch.n_steps - 1], dtype=np.int64)
            for mode in constants.MIRROR_MODES:
                b_cached = datasets.build_ddcl_step_examples(
                    ch, step_idx, ds_v3_f16, mirror_mode=mode, pool_ddcl_mert=True
                )
                self.assertEqual(b_cached["past_audio"].dtype, np.float16)
                self.assertEqual(
                    b_cached["motif_cand_feats"].shape,
                    (len(step_idx), 6, constants.MOTIF_V3_CAND_DIM),
                )
            self.assertEqual(load_calls, loads_after_prewarm)

            # Exact <= 1e-5 parity between cached pooled float32 and direct window pooling.
            ds_f32 = dataclasses.replace(ds_v3_f16, audio_cache_dtype="float32")
            charts_f32 = datasets.load_selection_split(ds_f32, split="val")
            ch32 = charts_f32[0]
            song_arr = ch32.load_song_audio()
            assert song_arr is not None
            ref_pooled = datasets.gather_ddcl_mert_pooled_windows(
                song_arr, ch32.times_sec, radius=ds_f32.audio_radius
            )
            cached_pooled = ch32.get_ddcl_mert_pooled(radius=ds_f32.audio_radius)
            np.testing.assert_allclose(cached_pooled, ref_pooled, atol=1e-6, rtol=1e-6)

            edge_idx = np.array(
                [0, 1, ch32.n_steps - 2, ch32.n_steps - 1], dtype=np.int64
            )
            b_fast = datasets.build_ddcl_step_examples(
                ch32, edge_idx, ds_f32, mirror_mode=2, pool_ddcl_mert=True
            )
            b_raw = datasets.build_ddcl_step_examples(
                ch32, edge_idx, ds_f32, mirror_mode=2, pool_ddcl_mert=False
            )
            exp_ddcl = config.SelectionExperimentConfig(
                dataset=ds_f32,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    fc_dims=(16, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    mert_dim=_SMALL_MERT_DIM,
                    ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                ),
                run=config.SelectionRunConfig(),
            )
            mdl = models.build_selection_model(exp_ddcl)
            mdl.eval()
            with torch.no_grad():
                l_fast = mdl(
                    torch.from_numpy(b_fast["prev_tokens"]),
                    torch.from_numpy(b_fast["aux"]),
                    past_audio=torch.from_numpy(b_fast["past_audio"]),
                    future_audio=torch.from_numpy(b_fast["future_audio"]),
                )["logits"]
                l_raw = mdl(
                    torch.from_numpy(b_raw["prev_tokens"]),
                    torch.from_numpy(b_raw["aux"]),
                    past_audio=torch.from_numpy(b_raw["past_audio"]),
                    future_audio=torch.from_numpy(b_raw["future_audio"]),
                )["logits"]
                self.assertLessEqual((l_fast - l_raw).abs().max().item(), 1e-5)


class EmaDecayAndStep0K4TtaTest(unittest.TestCase):
    def test_ema_decay_validation_dual_eval_and_resume(self) -> None:
        """ema_decay > 0 maintains shadow weights, saves best_ema/last_ema, and resumes."""
        self.assertEqual(config.SelectionRunConfig().ema_decay, 0.0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(ema_decay=-0.1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(ema_decay=1.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "ema_run"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=2,
                    context_len=16,
                    batch_size=4,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=16,
                    lstm_layers=1,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=2,
                    steps_per_epoch=3,
                    eval_every_epochs=1,
                    learning_rate=5e-3,
                    ema_decay=0.9,
                    mixed_precision=False,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            for fname in (
                "best.pt",
                "best_acc.pt",
                "best_ema.pt",
                "last.pt",
                "last_ema.pt",
                "resume_state.pt",
                "val_metrics.json",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"missing {fname}")

            self.assertIn("best_ema_val_loss", summary)
            self.assertIn("best_ema_val_acc", summary)
            self.assertTrue(np.isfinite(summary["best_ema_val_loss"]))
            self.assertLessEqual(
                summary["best_val_loss"], summary["best_ema_val_loss"] + 1e-6
            )

            m_best_ema, _, extra_ema = models.load_selection_checkpoint(
                out_dir / "best_ema.pt", device="cpu"
            )
            self.assertTrue(extra_ema.get("ema"))
            m_last, _, _ = models.load_selection_checkpoint(
                out_dir / "last.pt", device="cpu"
            )
            m_last_ema, _, extra_last_ema = models.load_selection_checkpoint(
                out_dir / "last_ema.pt", device="cpu"
            )
            self.assertTrue(extra_last_ema.get("ema"))
            max_diff = max(
                float((p1 - p2).abs().max().item())
                for p1, p2 in zip(
                    m_last.parameters(), m_last_ema.parameters(), strict=True
                )
            )
            self.assertGreater(max_diff, 1e-6)
            del m_best_ema

            # Resume for epoch 3 and confirm clean resume state propagation.
            exp_resume = dataclasses.replace(
                exp, run=dataclasses.replace(exp.run, epoch=3, resume=True)
            )
            sum_resumed = trainers.train_selection(
                exp_resume, device="cpu", precision="fp32"
            )
            self.assertTrue(np.isfinite(sum_resumed["best_ema_val_loss"]))
            _, _, extra_last3 = models.load_selection_checkpoint(
                out_dir / "last_ema.pt", device="cpu"
            )
            self.assertEqual(extra_last3.get("epoch"), 3)

    def test_k4_tta_keep_step0_across_eval_and_ensemble(self) -> None:
        """--k4_tta_keep_step0 preserves m=0 identity logits at t=0 and K4 at t>=1."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ckpt_paths: list[pathlib.Path] = []
            for idx_m, mtype in enumerate(
                (constants.MODEL_TYPE_DDC, constants.MODEL_TYPE_DDCL)
            ):
                out_dir = root / f"ckpt_{idx_m}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=3,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=mtype,
                        lstm_units=16,
                        lstm_layers=1,
                        convlstm_filters=(4, 8),
                        fc_dims=(16, 16),
                        fc_dropout=0.0,
                        lstm_dropout=0.0,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=20 + idx_m,
                    ),
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(50 + idx_m)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, out_dir / "best.pt"
                )
                ckpt_paths.append(out_dir / "best.pt")

            mdl, exp_loaded, _ = models.load_selection_checkpoint(
                ckpt_paths[0], device="cpu"
            )
            val_charts = datasets.load_selection_split(exp_loaded.dataset, split="val")
            chart = val_charts[0]

            lg_m0 = evaluation.predict_chart_logits(
                mdl, chart, exp_loaded, device=torch.device("cpu"), mirror_mode=0
            )
            lg_k4_all = evaluation.predict_chart_logits_k4_tta(
                mdl, chart, exp_loaded, device=torch.device("cpu"), keep_step0=False
            )
            lg_k4_s0 = evaluation.predict_chart_logits_k4_tta(
                mdl, chart, exp_loaded, device=torch.device("cpu"), keep_step0=True
            )
            np.testing.assert_allclose(lg_k4_s0[0], lg_m0[0], atol=1e-6)
            np.testing.assert_allclose(lg_k4_s0[1:], lg_k4_all[1:], atol=1e-6)
            self.assertGreater(float(np.max(np.abs(lg_k4_s0[0] - lg_k4_all[0]))), 1e-4)

            eval_s0_json = root / "eval_k4_s0.json"
            self.assertEqual(
                selection_eval.main(
                    [
                        "--checkpoint",
                        str(ckpt_paths[0]),
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--k4_tta",
                        "--k4_tta_keep_step0",
                        "--output_json",
                        str(eval_s0_json),
                    ]
                ),
                0,
            )
            rep_eval = json.loads(eval_s0_json.read_text(encoding="utf-8"))
            self.assertIn("k4_tta", rep_eval)
            self.assertTrue(np.isfinite(rep_eval["k4_tta"]["micro"]["loss"]))

            ens_s0_json = root / "ens_k4_s0.json"
            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        "--checkpoints",
                        str(ckpt_paths[0]),
                        str(ckpt_paths[1]),
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--skip_freerun",
                        "--k4_tta",
                        "--k4_tta_keep_step0",
                        "--output_json",
                        str(ens_s0_json),
                    ]
                ),
                0,
            )
            rep_ens = json.loads(ens_s0_json.read_text(encoding="utf-8"))
            self.assertIn("k4_tta", rep_ens)
            self.assertEqual(rep_ens["k4_tta"]["micro"]["n_steps"], 24)

    def test_oof_meta_router_hybrid_inner_cv_and_cli(self) -> None:
        """--meta_router_hybrid runs inner song-grouped CV (alpha_logp, T_ens) cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            idx_payload = json.loads(idx_path.read_text(encoding="utf-8"))
            base_val_entry = dict(idx_payload["entries"][1])
            for extra_i in range(2, 6):
                new_id = f"song_val_{extra_i}"
                dst_dir = root / "pack" / new_id
                shutil.copytree(root / "pack" / "song_val", dst_dir)
                for fname in (
                    "song_val.chart.json",
                    "song_val.mert.npy",
                    "song_val.ogg",
                ):
                    (dst_dir / fname).rename(
                        dst_dir / fname.replace("song_val", new_id)
                    )
                cpath = dst_dir / f"{new_id}.chart.json"
                cpayload = json.loads(cpath.read_text(encoding="utf-8"))
                cpayload["normalized_id"] = new_id
                cpayload["source_pack_relpath"] = f"pack/{new_id}"
                cpayload["audio_filename"] = f"{new_id}.ogg"
                cpayload["audio_resolved_relpath"] = f"pack/{new_id}/{new_id}.ogg"
                cpath.write_text(json.dumps(cpayload), encoding="utf-8")
                entry = dict(base_val_entry)
                entry.update(
                    {
                        "normalized_id": new_id,
                        "output_relpath": f"pack/{new_id}",
                        "chart_relpath": f"pack/{new_id}/{new_id}.chart.json",
                        "audio_relpath": f"pack/{new_id}/{new_id}.ogg",
                    }
                )
                idx_payload["entries"].append(entry)
            idx_path.write_text(json.dumps(idx_payload), encoding="utf-8")

            ckpt_paths: list[pathlib.Path] = []
            for idx_m, mtype in enumerate(
                (constants.MODEL_TYPE_DDC, constants.MODEL_TYPE_DDCL)
            ):
                out_dir = root / f"ckpt_{idx_m}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=3,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=mtype,
                        lstm_units=16,
                        lstm_layers=1,
                        convlstm_filters=(4, 8),
                        fc_dims=(16, 16),
                        fc_dropout=0.0,
                        lstm_dropout=0.0,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=30 + idx_m,
                    ),
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(50 + idx_m)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, out_dir / "best.pt"
                )
                ckpt_paths.append(out_dir / "best.pt")

            hyb_json = root / "ens_hybrid.json"
            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        "--checkpoints",
                        str(ckpt_paths[0]),
                        str(ckpt_paths[1]),
                        "--weights",
                        "0.55",
                        "0.45",
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--skip_freerun",
                        "--k4_tta",
                        "--k4_tta_keep_step0",
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "5",
                        "--meta_router_rich_features",
                        "--meta_router_hybrid",
                        "--output_json",
                        str(hyb_json),
                    ]
                ),
                0,
            )
            rep_hyb = json.loads(hyb_json.read_text(encoding="utf-8"))
            for key in ("oof_meta_router", "k4_tta_oof_meta_router"):
                self.assertIn(key, rep_hyb)
                rk = rep_hyb[key]
                self.assertTrue(rk["hybrid"])
                self.assertTrue(rk["rich_features"])
                self.assertEqual(rk["blend_mode"], "hybrid")
                self.assertEqual(rk["n_songs"], 5)
                self.assertEqual(rk["n_folds"], 5)
                self.assertEqual(rk["micro"]["n_steps"], 120)
                self.assertTrue(np.isfinite(rk["micro"]["loss"]))
                self.assertEqual(len(rk["fold_temperatures"]), 5)
                self.assertEqual(len(rk["hybrid_inner_cv_params"]), 5)
                for hp in rk["hybrid_inner_cv_params"]:
                    self.assertTrue(0.0 <= hp["alpha_logp"] <= 1.0)
                    self.assertTrue(0.85 <= hp["t_ens"] <= 1.15)

            # Edge case: 2-song dataset -> 1 train song per outer fold fallback.
            val_charts = datasets.load_selection_split(
                config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                ),
                split="val",
            )[:2]
            rng = np.random.default_rng(9)
            fake_logits = [
                [
                    rng.normal(size=(c.n_steps, constants.N_ARROW_CLASSES)).astype(
                        np.float32
                    )
                    for _ in range(2)
                ]
                for c in val_charts
            ]
            rep_2song = eval_selection_ensemble.evaluate_oof_meta_router(
                val_charts,
                fake_logits,
                [0.5, 0.5],
                n_folds=2,
                rich_features=True,
                hybrid=True,
            )
            self.assertTrue(rep_2song["hybrid"])
            self.assertEqual(rep_2song["n_folds"], 2)
            self.assertTrue(np.isfinite(rep_2song["micro"]["loss"]))


class MotifV3RhythmAndFutureLookaheadTest(unittest.TestCase):
    """Tests for Wave-4 Motif v3 rhythm context and future rhythm lookahead."""

    def test_wave4_config_defaults_and_aux_slices(self) -> None:
        """Default Wave-4 flags stay False; enabling keeps aux & BiAudio intact."""
        ds_def = config.SelectionDatasetConfig(training_index_path="dummy.csv")
        self.assertFalse(ds_def.use_motif_v3_rhythm_context)
        self.assertFalse(ds_def.use_future_rhythm_lookahead)
        self.assertIsNone(ds_def.future_rhythm_lookahead_slice)
        self.assertEqual(
            config.effective_motif_v3_cand_dim(ds_def),
            constants.MOTIF_V3_CAND_DIM,
        )

        ds_base = config.SelectionDatasetConfig(
            training_index_path="dummy.csv",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_motif_input=True,
            motif_version=3,
            use_sustain_to_next_input=True,
        )
        ds_w4 = dataclasses.replace(
            ds_base,
            use_motif_v3_rhythm_context=True,
            use_future_rhythm_lookahead=True,
        )
        self.assertEqual(
            ds_w4.aux_dim,
            ds_base.aux_dim + constants.FUTURE_RHYTHM_LOOKAHEAD_DIM,
        )
        s2n_sl = ds_w4.sustain_to_next_slice
        look_sl = ds_w4.future_rhythm_lookahead_slice
        self.assertIsNotNone(s2n_sl)
        self.assertIsNotNone(look_sl)
        assert s2n_sl is not None and look_sl is not None
        self.assertEqual(look_sl[0], s2n_sl[1])
        self.assertEqual(look_sl[1] - look_sl[0], constants.FUTURE_RHYTHM_LOOKAHEAD_DIM)
        self.assertEqual(look_sl[1], ds_w4.aux_dim)
        # Future rhythm lookahead contains zero arrow labels, so BiAudio retains it.
        audio_idx = set(ds_w4.audio_aux_indices)
        for col in range(look_sl[0], look_sl[1]):
            self.assertIn(col, audio_idx)
        self.assertEqual(
            config.effective_motif_v3_cand_dim(ds_w4),
            constants.MOTIF_V3_CAND_PLUS_DIM,
        )
        self.assertEqual(constants.MOTIF_V3_CAND_PLUS_DIM, 59)

        # Round-trip serialization preserves both flags.
        exp = config.SelectionExperimentConfig(
            dataset=ds_w4,
            model=config.SelectionModelConfig(),
            run=config.SelectionRunConfig(),
        )
        loaded = config.SelectionExperimentConfig.from_dict(exp.as_dict())
        self.assertTrue(loaded.dataset.use_motif_v3_rhythm_context)
        self.assertTrue(loaded.dataset.use_future_rhythm_lookahead)

    def test_motif_v3_rhythm_context_exact_causality_k4_and_step_parity(self) -> None:
        """Verify Wave-4 [55..58] values, strict causality, K4 invariance, and cache."""
        # Sequence engineered with repeated motifs and consecutive D/U chains:
        # 0:L(0100->64? no, use _arrow_code), let's spell exact rows:
        # 0:D, 1:U, 2:D -> at s=3: consec_du[3]=3
        # 3:L -> resets -> at s=4: consec_du[4]=0
        # 4:D, 5:U, 6:R -> at s=7: D(7), U(8), R? No: use D(4),U(5),D(6) so at s=7 consec_du=3,
        # and at s=7 match candidate j=3? Let's test exact values cleanly!
        rows = [
            "0100",  # 0: D (consec_du before 0 = 0)
            "0010",  # 1: U (consec_du before 1 = 1)
            "0100",  # 2: D (consec_du before 2 = 2)
            "1000",  # 3: L (consec_du before 3 = 3)
            "0100",  # 4: D (consec_du before 4 = 0)
            "0010",  # 5: U (consec_du before 5 = 1)
            "0100",  # 6: D (consec_du before 6 = 2)
            "0001",  # 7: R (consec_du before 7 = 3)
        ]
        codes = np.array([_arrow_code(r) for r in rows], dtype=np.int64)
        # Beats: bar 0 (0.0..3.5) and bar 1 (4.0, 4.5, 5.0, 7.9 -> 7.9%4=3.9 vs 3.5 diff=0.4;
        # set beat[6]=2.0, beat[7]=4.0 and beat[3]=7.9 for circular wrap test: |(3.9)-(0.0)| -> 0.1<=0.125)
        beats = np.array([0.0, 0.5, 1.0, 7.9, 1.5, 2.0, 2.5, 4.0], dtype=np.float64)
        n = len(codes)
        top_k = 2
        cand_idx = np.full((n, top_k), -1, dtype=np.int64)
        cand_sim = np.zeros((n, top_k), dtype=np.float32)
        cand_lag = np.zeros((n, top_k), dtype=np.float32)
        # At t=7: candidate j=3 shares L<->R (m=1 LR flip) across p1(D==D), p2(U==U), p3(D==D),
        # consec_du[7]=3 == consec_du[3]=3, and circular bar phase |4.0%4 - 7.9%4| = 0.1 <= 0.125!
        cand_idx[7, 0] = 3
        cand_sim[7, 0] = 0.9
        cand_lag[7, 0] = 3.9
        # Candidate j=4 has p1(D!=L) -> p12_same_m=0, p123_same_m=0, consec_du[4]=0!=3 -> 0,
        # bar phase |0.0 - 1.5|=1.5 > 0.125 -> 0.
        cand_idx[7, 1] = 4
        cand_sim[7, 1] = 0.5
        cand_lag[7, 1] = 2.5
        motif_idx = motif.CausalMotifIndex(
            match_idx=cand_idx[:, 0],
            match_sim=cand_sim[:, 0],
            match_beat_lag=cand_lag[:, 0],
            cand_idx=cand_idx,
            cand_sim=cand_sim,
            cand_beat_lag=cand_lag,
        )

        cf_seq, ct_seq, cv_seq = motif.compute_motif_v3_candidates_sequence(
            codes,
            motif_idx,
            min_sim=0.0,
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=beats,
        )
        self.assertEqual(cf_seq.shape, (n, top_k + 2, 59))
        # Candidate 0 at t=7 matches all 4 context flags.
        np.testing.assert_allclose(cf_seq[7, 0, 55:59], [1.0, 1.0, 1.0, 1.0], atol=1e-6)
        # Candidate 1 at t=7 matches none.
        np.testing.assert_allclose(cf_seq[7, 1, 55:59], [0.0, 0.0, 0.0, 0.0], atol=1e-6)

        # Bit-exact step-by-step vs vectorized sequence parity.
        for t in range(n):
            cf_s, ct_s, cv_s = motif.motif_v3_candidates_for_step(
                t,
                codes[:t],
                motif_idx,
                min_sim=0.0,
                include_prev_cont=True,
                include_rhythm_context=True,
                beats=beats,
            )
            np.testing.assert_allclose(cf_s, cf_seq[t], atol=1e-6)
            np.testing.assert_array_equal(ct_s, ct_seq[t])
            np.testing.assert_array_equal(cv_s, cv_seq[t])

        # Strict causality: mutating codes[6:] must not change features[<=6].
        codes_fut = codes.copy()
        codes_fut[6:] = _arrow_code("1111")
        cf_fut, _, _ = motif.compute_motif_v3_candidates_sequence(
            codes_fut,
            motif_idx,
            min_sim=0.0,
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=beats,
        )
        np.testing.assert_allclose(cf_seq[:7], cf_fut[:7], atol=1e-6)

        # Klein-4 invariance of [55:59] across all mirror modes 0..3.
        for mode in range(4):
            m_codes = hold_state.mirror_arrow_codes(codes, mode)
            cf_m, _, _ = motif.compute_motif_v3_candidates_sequence(
                m_codes,
                motif_idx,
                min_sim=0.0,
                include_prev_cont=True,
                include_rhythm_context=True,
                beats=beats,
            )
            np.testing.assert_allclose(
                cf_m[:, :, 55:59], cf_seq[:, :, 55:59], atol=1e-6
            )

        # Cache key separation in SelectionChart.get_motif_v3_candidates.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_off = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_rhythm_context=False,
            )
            ds_on = dataclasses.replace(ds_off, use_motif_v3_rhythm_context=True)
            ch = datasets.load_selection_split(ds_off, split="val")[0]
            cf_55, _, _ = ch.get_motif_v3_candidates(ds_off, mirror_mode=0)
            cf_59, _, _ = ch.get_motif_v3_candidates(ds_on, mirror_mode=0)
            self.assertEqual(cf_55.shape[-1], 55)
            self.assertEqual(cf_59.shape[-1], 59)
            np.testing.assert_allclose(cf_59[:, :, :55], cf_55, atol=1e-6)

    def test_future_rhythm_lookahead_exact_and_arrow_invariant(self) -> None:
        """Verify future rhythm lookahead values, zero arrow dependence, and cache key."""
        # Beats: 3 fast 16ths (0.25) -> gap (1.0) -> 2 fast 16ths (0.25)
        beats = np.array([0.0, 0.25, 0.5, 0.75, 1.75, 2.0, 2.25], dtype=np.float32)
        dt_prev = np.zeros_like(beats)
        dt_prev[1:] = beats[1:] - beats[:-1]
        dt_next = np.zeros_like(beats)
        dt_next[:-1] = beats[1:] - beats[:-1]

        feat = motif.compute_future_rhythm_lookahead_features(dt_prev, dt_next)
        self.assertEqual(feat.shape, (len(beats), 8))
        denom = float(np.log1p(constants.MAX_DELTA_BEATS))
        # At t=0: dt_next[0..3] = [0.25, 0.25, 0.25, 1.0]; dt_next[3]=1.0, dt_next[4]=0.25
        self.assertAlmostEqual(
            float(feat[0, 0]), float(np.log1p(1.0) / denom), places=5
        )  # dt_next_3
        self.assertAlmostEqual(
            float(feat[0, 1]), float(np.log1p(0.25) / denom), places=5
        )  # dt_next_4
        self.assertAlmostEqual(
            float(feat[0, 2]), float(np.log1p(1.0) / denom), places=5
        )  # max_ahead
        self.assertAlmostEqual(
            float(feat[0, 3]), float(np.log1p(0.25) / denom), places=5
        )  # min_ahead
        # From t=0, steps 0,1,2 have dt_next=0.25 (stream_len_ahead=3 -> 3/8).
        self.assertAlmostEqual(float(feat[0, 4]), 3.0 / 8.0, places=5)
        self.assertAlmostEqual(float(feat[0, 5]), 0.0, places=5)
        # Step t=3 is exiting fast stream into gap (dt_prev[3]=0.25, dt_next[3]=1.0).
        self.assertAlmostEqual(float(feat[3, 6]), 1.0, places=6)
        self.assertAlmostEqual(float(feat[3, 7]), 0.0, places=6)
        # Step t=4 is entering fast stream from gap (dt_prev[4]=1.0, dt_next[4]=0.25).
        self.assertAlmostEqual(float(feat[4, 6]), 0.0, places=6)
        self.assertAlmostEqual(float(feat[4, 7]), 1.0, places=6)
        # Behind step t=3 has 3 fast steps (dt_prev[1,2,3]=0.25 -> 3/8).
        self.assertAlmostEqual(float(feat[3, 5]), 3.0 / 8.0, places=5)

        # Chart-level aux invariance to future/all arrow mutations and K4 mirroring.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_off = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                use_future_rhythm_lookahead=False,
            )
            ds_on = dataclasses.replace(ds_off, use_future_rhythm_lookahead=True)
            ch = datasets.load_selection_split(ds_on, split="val")[0]
            aux_off = datasets.build_aux_features(ch, ds_off)
            aux_on = datasets.build_aux_features(ch, ds_on)
            self.assertEqual(aux_on.shape[1] - aux_off.shape[1], 8)
            zero_codes = np.zeros_like(ch.arrow_codes)
            ch_mut = dataclasses.replace(
                ch,
                arrow_codes=zero_codes,
                hold_states=hold_state.compute_causal_hold_states(zero_codes),
            )
            aux_mut = datasets.build_aux_features(ch_mut, ds_on)
            sl = ds_on.future_rhythm_lookahead_slice
            assert sl is not None
            np.testing.assert_allclose(
                aux_on[:, sl[0] : sl[1]], aux_mut[:, sl[0] : sl[1]], atol=1e-6
            )
            for mode in range(4):
                aux_m = datasets.build_aux_features(ch, ds_on, mirror_mode=mode)
                np.testing.assert_allclose(
                    aux_m[:, sl[0] : sl[1]], aux_on[:, sl[0] : sl[1]], atol=1e-6
                )

    def test_wave4_e2e_ddc_ddcl_itgpt_train_causality_parity_k4(self) -> None:
        """Train/eval DDC, DDCL, and ITGPT w/ Wave-4 + BiAudio; verify causality <=1e-6 & parity <=1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=32,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            specs = [
                (
                    "ddc_w4",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_dim=16,
                        ddc_step_mert_dropout=0.0,
                    ),
                ),
                (
                    "ddcl_w4",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=32,
                        lstm_layers=1,
                        lstm_dropout=0.0,
                        fc_dims=(32, 32),
                        fc_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=16,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
                (
                    "itgpt_w4",
                    dataclasses.replace(base_ds, use_motif_v3_prev_cont=True),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=32,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        use_rvq=False,
                        use_abs_pos=False,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
            ]
            for name, ds_cfg, mc_cfg in specs:
                with self.subTest(model=name):
                    exp = config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            model_output_dir=str(root / name),
                        ),
                    )
                    summary = trainers.train_selection(
                        exp, device="cpu", precision="fp32"
                    )
                    self.assertTrue(np.isfinite(summary["best_val_loss"]))
                    trained, loaded_exp, _ = models.load_selection_checkpoint(
                        root / name / "best.pt", device="cpu"
                    )
                    trained.eval()
                    val_charts = datasets.load_selection_split(
                        loaded_exp.dataset, split="val"
                    )
                    ch_gt = val_charts[0]
                    n = ch_gt.n_steps

                    # Batch shapes carry cand_dim=59.
                    rng = np.random.default_rng(7)
                    seq_b = datasets.sample_sequence_batch(
                        val_charts, loaded_exp.dataset, rng, batch_size=2
                    )
                    exp_slots = config.effective_motif_v3_num_candidates(
                        loaded_exp.dataset, loaded_exp.model
                    )
                    self.assertEqual(
                        seq_b["motif_cand_feats"].shape,
                        (2, 32, exp_slots, constants.MOTIF_V3_CAND_PLUS_DIM),
                    )

                    # Strict autoregressive causality <= 1e-6 via predict_chart_logits.
                    k = min(8, n // 2)
                    fut_codes = ch_gt.arrow_codes.copy()
                    fut_codes[k:] = (fut_codes[k:] + 9) % constants.N_ARROW_CLASSES
                    ch_fut = dataclasses.replace(
                        ch_gt,
                        arrow_codes=fut_codes,
                        hold_states=hold_state.compute_causal_hold_states(fut_codes),
                        panel_recency=None,
                        foot_stance=None,
                    )
                    tf_logits = evaluation.predict_chart_logits(
                        trained, ch_gt, loaded_exp, device=torch.device("cpu")
                    )
                    tf_fut = evaluation.predict_chart_logits(
                        trained, ch_fut, loaded_exp, device=torch.device("cpu")
                    )
                    np.testing.assert_allclose(
                        tf_logits[: k + 1], tf_fut[: k + 1], atol=1e-6, rtol=1e-6
                    )

                    # Incremental decoding vs predict_chart_logits parity <= 1e-5.
                    state = evaluation._init_ensemble_member_state(
                        trained, loaded_exp, ch_gt, device=torch.device("cpu")
                    )
                    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
                    last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
                    has_active = np.zeros((constants.N_PANELS,), dtype=bool)
                    foot_st = hold_state.FootStanceState()
                    inc_logits = np.zeros_like(tf_logits)
                    for t in range(n):
                        inc_logits[t] = evaluation._step_ensemble_member_logits(
                            state,
                            t,
                            generated=ch_gt.arrow_codes[:t],
                            holding=holding,
                            last_active_beat=last_active,
                            has_active=has_active,
                            device=torch.device("cpu"),
                            foot_state=foot_st,
                        )
                        code_t = int(ch_gt.arrow_codes[t])
                        holding = hold_state.update_hold_state(holding, code_t)
                        last_active, has_active = hold_state.update_panel_recency_state(
                            last_active, has_active, code_t, float(ch_gt.beats[t])
                        )
                        foot_st = hold_state.update_foot_stance_state(
                            foot_st,
                            code_t,
                            float(ch_gt.beats[t]),
                            float(ch_gt.times_sec[t]),
                        )
                    np.testing.assert_allclose(
                        tf_logits, inc_logits, atol=1e-5, rtol=1e-5
                    )

                    # Free-run independence + K4-TTA equivariance.
                    ch_zero = dataclasses.replace(
                        ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
                    )
                    np.testing.assert_array_equal(
                        evaluation.generate_chart_autoregressive(
                            trained,
                            ch_gt,
                            loaded_exp,
                            device=torch.device("cpu"),
                            greedy=True,
                        ),
                        evaluation.generate_chart_autoregressive(
                            trained,
                            ch_zero,
                            loaded_exp,
                            device=torch.device("cpu"),
                            greedy=True,
                        ),
                    )
                    ch_gt_lr = dataclasses.replace(
                        ch_gt,
                        arrow_codes=hold_state.mirror_arrow_codes(ch_gt.arrow_codes, 1),
                        hold_states=hold_state.mirror_panel_features(
                            ch_gt.hold_states, 1
                        ),
                        panel_recency=(
                            hold_state.mirror_panel_features(ch_gt.panel_recency, 1)
                            if ch_gt.panel_recency is not None
                            else None
                        ),
                        foot_stance=(
                            hold_state.mirror_foot_stance_features(ch_gt.foot_stance, 1)
                            if ch_gt.foot_stance is not None
                            else None
                        ),
                    )
                    k4_orig = evaluation.predict_chart_logits_k4_tta(
                        trained, ch_gt, loaded_exp, device=torch.device("cpu")
                    )
                    k4_lr = evaluation.predict_chart_logits_k4_tta(
                        trained, ch_gt_lr, loaded_exp, device=torch.device("cpu")
                    )
                    np.testing.assert_allclose(
                        k4_orig,
                        hold_state.mirror_class_distribution(k4_lr, 1),
                        atol=1e-4,
                    )


class RsiSpeedupParityTest(unittest.TestCase):
    def test_eval_ensemble_model_major_m0_reuse_logits_cache_and_k4_only(self) -> None:
        """Verify <= 1e-5 parity for model-major m=0 reuse, --logits_cache_dir, and --k4_tta_only."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            idx_payload = json.loads(idx_path.read_text(encoding="utf-8"))
            dst_dir = root / "pack" / "song_val_2"
            shutil.copytree(root / "pack" / "song_val", dst_dir)
            for fname in ("song_val.chart.json", "song_val.mert.npy", "song_val.ogg"):
                (dst_dir / fname).rename(
                    dst_dir / fname.replace("song_val", "song_val_2")
                )
            cpath = dst_dir / "song_val_2.chart.json"
            cpayload = json.loads(cpath.read_text(encoding="utf-8"))
            cpayload["normalized_id"] = "song_val_2"
            cpayload["source_pack_relpath"] = "pack/song_val_2"
            cpayload["audio_filename"] = "song_val_2.ogg"
            cpayload["audio_resolved_relpath"] = "pack/song_val_2/song_val_2.ogg"
            cpath.write_text(json.dumps(cpayload), encoding="utf-8")
            val_entry = dict(idx_payload["entries"][1])
            val_entry.update(
                {
                    "normalized_id": "song_val_2",
                    "output_relpath": "pack/song_val_2",
                    "chart_relpath": "pack/song_val_2/song_val_2.chart.json",
                    "audio_relpath": "pack/song_val_2/song_val_2.ogg",
                }
            )
            idx_payload["entries"].append(val_entry)
            idx_path.write_text(json.dumps(idx_payload), encoding="utf-8")

            ckpt_paths: list[pathlib.Path] = []
            for idx_m, mtype in enumerate(
                (constants.MODEL_TYPE_DDC, constants.MODEL_TYPE_DDCL)
            ):
                out_dir = root / f"ckpt_{idx_m}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=3,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=mtype,
                        lstm_units=16,
                        lstm_layers=1,
                        convlstm_filters=(4, 8),
                        fc_dims=(16, 16),
                        fc_dropout=0.0,
                        lstm_dropout=0.0,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=40 + idx_m,
                    ),
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(50 + idx_m)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, out_dir / "best.pt"
                )
                ckpt_paths.append(out_dir / "best.pt")

            # 1. Direct m=0 reuse parity against standalone predict_chart_logits[_k4_tta].
            mdl0, exp0, _ = models.load_selection_checkpoint(
                ckpt_paths[0], device="cpu"
            )
            val_charts = datasets.load_selection_split(exp0.dataset, split="val")
            s_col, k4_col = eval_selection_ensemble._collect_single_model_chart_logits(
                mdl0,
                exp0,
                val_charts,
                blend_mode="probs",
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                return_single_view=True,
            )
            assert s_col is not None and k4_col is not None
            for c_i, ch in enumerate(val_charts):
                ref_s = evaluation.predict_chart_logits(
                    mdl0, ch, exp0, device=torch.device("cpu"), mirror_mode=0
                )
                ref_k4 = evaluation.predict_chart_logits_k4_tta(
                    mdl0,
                    ch,
                    exp0,
                    device=torch.device("cpu"),
                    blend_mode="probs",
                    keep_step0=True,
                )
                np.testing.assert_allclose(s_col[c_i], ref_s, atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(k4_col[c_i], ref_k4, atol=1e-5, rtol=1e-5)

            # 2. Uncached vs cached (--logits_cache_dir) + zero-reload cache hit proof.
            rep_uncached = eval_selection_ensemble.evaluate_selection_ensemble(
                ckpt_paths,
                weights=[0.6, 0.4],
                blend_mode="probs",
                split="val",
                device="cpu",
                include_freerun=False,
                k4_tta=True,
                k4_tta_keep_step0=True,
                oof_meta_router=True,
                meta_router_folds=2,
            )
            cache_dir = root / "logits_cache"
            rep_cached_write = eval_selection_ensemble.evaluate_selection_ensemble(
                ckpt_paths,
                weights=[0.6, 0.4],
                blend_mode="probs",
                split="val",
                device="cpu",
                include_freerun=False,
                k4_tta=True,
                k4_tta_keep_step0=True,
                logits_cache_dir=cache_dir,
                oof_meta_router=True,
                meta_router_folds=2,
            )
            self.assertEqual(len(list(cache_dir.glob("*.npz"))), 4)
            with mock.patch.object(
                models,
                "load_selection_checkpoint",
                side_effect=AssertionError("cache hit must not reload checkpoints"),
            ):
                rep_cached_hit = eval_selection_ensemble.evaluate_selection_ensemble(
                    ckpt_paths,
                    weights=[0.6, 0.4],
                    blend_mode="probs",
                    split="val",
                    device="cpu",
                    include_freerun=False,
                    k4_tta=True,
                    k4_tta_keep_step0=True,
                    logits_cache_dir=cache_dir,
                    oof_meta_router=True,
                    meta_router_folds=2,
                )

            for key in ("eval", "k4_tta", "oof_meta_router", "k4_tta_oof_meta_router"):
                self.assertAlmostEqual(
                    rep_uncached[key]["micro"]["loss"],
                    rep_cached_write[key]["micro"]["loss"],
                    places=6,
                )
                self.assertAlmostEqual(
                    rep_uncached[key]["micro"]["loss"],
                    rep_cached_hit[key]["micro"]["loss"],
                    places=6,
                )

            # 3. max_charts=1 gets a distinct cache key and never collides.
            rep_cap1 = eval_selection_ensemble.evaluate_selection_ensemble(
                ckpt_paths,
                weights=[0.6, 0.4],
                blend_mode="probs",
                split="val",
                device="cpu",
                max_charts=1,
                include_freerun=False,
                k4_tta=True,
                logits_cache_dir=cache_dir,
            )
            self.assertEqual(rep_cap1["eval"]["micro"]["n_charts"], 1)
            self.assertEqual(rep_cap1["eval"]["micro"]["n_steps"], 24)

            # 4. --k4_tta_only skips single-view eval/router and matches K4 metrics.
            k4_only_json = root / "ens_k4_only.json"
            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        "--checkpoints",
                        str(ckpt_paths[0]),
                        str(ckpt_paths[1]),
                        "--weights",
                        "0.6",
                        "0.4",
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--skip_freerun",
                        "--k4_tta",
                        "--k4_tta_keep_step0",
                        "--k4_tta_only",
                        "--logits_cache_dir",
                        str(cache_dir),
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "2",
                        "--output_json",
                        str(k4_only_json),
                    ]
                ),
                0,
            )
            rep_k4_only = json.loads(k4_only_json.read_text(encoding="utf-8"))
            self.assertNotIn("eval", rep_k4_only)
            self.assertNotIn("oof_meta_router", rep_k4_only)
            for key in ("k4_tta", "k4_tta_oof_meta_router"):
                self.assertAlmostEqual(
                    rep_k4_only[key]["micro"]["loss"],
                    rep_uncached[key]["micro"]["loss"],
                    places=6,
                )

    def test_cache_teacher_logits_streaming_and_no_amp_parity(self) -> None:
        """Model-major streaming teacher caching matches manual K4 ensemble blend."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ckpt_paths: list[pathlib.Path] = []
            for idx_m, mtype in enumerate(
                (constants.MODEL_TYPE_DDC, constants.MODEL_TYPE_DDCL)
            ):
                out_dir = root / f"t_ckpt_{idx_m}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=3,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=mtype,
                        lstm_units=16,
                        lstm_layers=1,
                        convlstm_filters=(4, 8),
                        fc_dims=(16, 16),
                        fc_dropout=0.0,
                        lstm_dropout=0.0,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=50 + idx_m,
                    ),
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(50 + idx_m)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, out_dir / "best.pt"
                )
                ckpt_paths.append(out_dir / "best.pt")

            loaded = [
                models.load_selection_checkpoint(p, device="cpu")[:2]
                for p in ckpt_paths
            ]
            val_chart = datasets.load_selection_split(
                loaded[0][1].dataset, split="val"
            )[0]

            for blend_mode in ("probs", "logits"):
                per_model = [
                    evaluation.predict_chart_logits_k4_tta(
                        mdl,
                        val_chart,
                        exp,
                        device=torch.device("cpu"),
                        blend_mode=blend_mode,
                    )
                    for mdl, exp in loaded
                ]
                ref_logits = evaluation.blend_selection_logits(
                    per_model, [0.6, 0.4], mode=blend_mode
                )
                ref_loss = evaluation.score_chart_logits(
                    ref_logits, val_chart.arrow_codes
                )
                ref_probs = cache_selection_teacher_logits._logits_to_probs(
                    ref_logits, temperature=1.5
                )

                out_npz = root / f"teacher_{blend_mode}.npz"
                out_json = root / f"teacher_{blend_mode}.json"
                rc = cache_selection_teacher_logits.main(
                    [
                        "--checkpoints",
                        str(ckpt_paths[0]),
                        str(ckpt_paths[1]),
                        "--weights",
                        "0.6",
                        "0.4",
                        "--blend_mode",
                        blend_mode,
                        "--k4_tta",
                        "--split",
                        "val",
                        "--top_k",
                        "32",
                        "--temperature",
                        "1.5",
                        "--device",
                        "cpu",
                        "--no_amp",
                        "--output",
                        str(out_npz),
                        "--output_json",
                        str(out_json),
                    ]
                )
                self.assertEqual(rc, 0)
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(rep["amp"], "fp32")
                self.assertAlmostEqual(
                    rep["teacher_micro"]["loss"],
                    ref_loss["loss_sum"] / ref_loss["n_steps"],
                    places=6,
                )
                bundle = datasets.load_teacher_kd_bundle(out_npz)
                entry = bundle.get(val_chart.song_key, val_chart.difficulty)
                assert entry is not None
                expanded = datasets.gather_teacher_probs(
                    entry, np.arange(val_chart.n_steps, dtype=np.int64), mirror_mode=0
                )
                # Verify top-K mass & values match float16 quantization closely.
                top_idx = entry.top_k_indices
                assert top_idx is not None
                np.testing.assert_allclose(
                    np.take_along_axis(expanded, top_idx, axis=-1),
                    np.take_along_axis(ref_probs, top_idx, axis=-1),
                    atol=2e-3,
                )

            # Verify default use_amp=True path executes cleanly as well.
            rep_amp = cache_selection_teacher_logits.cache_selection_teacher_logits(
                ckpt_paths,
                root / "teacher_amp.npz",
                weights=[0.6, 0.4],
                k4_tta=True,
                split="val",
                device="cpu",
                use_amp=True,
            )
            self.assertTrue(np.isfinite(rep_amp["teacher_micro"]["loss"]))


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


class BatchedFreerunAndInferenceParityTest(unittest.TestCase):
    """Exact parity tests for batched free-run decoding, batched K4-TTA, and AMP."""

    def test_eval_amp_dtype_resolution(self) -> None:
        """Verify CPU/exact defaults stay fp32 while CUDA auto resolves bf16/fp16."""
        from unittest import mock

        cpu = torch.device("cpu")
        self.assertIsNone(evaluation._resolve_eval_amp_dtype(cpu, None))
        self.assertIsNone(evaluation._resolve_eval_amp_dtype(cpu, "auto"))
        self.assertIsNone(evaluation._resolve_eval_amp_dtype(cpu, "fp32"))

        cuda = torch.device("cuda:0")
        self.assertIsNone(evaluation._resolve_eval_amp_dtype(cuda, None))
        self.assertIsNone(evaluation._resolve_eval_amp_dtype(cuda, "fp32"))
        with (
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
            mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True),
        ):
            self.assertEqual(
                evaluation._resolve_eval_amp_dtype(cuda, "auto"), torch.bfloat16
            )
        with mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(7, 5)
        ):
            self.assertEqual(
                evaluation._resolve_eval_amp_dtype(cuda, "auto"), torch.float16
            )

    def test_batched_freerun_and_k4_tta_exact_parity_all_models(self) -> None:
        """Verify batched free-run & batched K4-TTA match batch=1 across DDC/DDCL/ITGPT."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=32,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            specs = [
                (
                    "ddc_batched",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_dim=16,
                        ddc_step_mert_dropout=0.0,
                    ),
                ),
                (
                    "ddcl_batched",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=32,
                        lstm_layers=1,
                        lstm_dropout=0.0,
                        fc_dims=(32, 32),
                        fc_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=16,
                        use_ddcl_future_rhythm=True,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
                (
                    "itgpt_short_batched",
                    dataclasses.replace(base_ds, use_motif_v3_prev_cont=True),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=32,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        use_rvq=False,
                        use_abs_pos=True,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
                (
                    "itgpt_long_batched",
                    dataclasses.replace(
                        base_ds,
                        context_len=10,
                        batch_size=2,
                        use_motif_v3_prev_cont=True,
                    ),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=32,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        use_rvq=False,
                        use_abs_pos=True,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
            ]
            for name, ds_cfg, mc_cfg in specs:
                with self.subTest(model=name):
                    exp = config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            model_output_dir=str(root / name),
                        ),
                    )
                    torch.manual_seed(42)
                    trained = models.build_selection_model(exp)
                    loaded_exp = exp
                    trained.eval()
                    if name == "ddc_batched":
                        (root / name).mkdir(parents=True, exist_ok=True)
                        models.save_selection_checkpoint(
                            trained, loaded_exp, root / name / "best.pt"
                        )
                    val_ch = datasets.load_selection_split(
                        loaded_exp.dataset, split="val"
                    )[0]
                    # Heterogeneous lengths (incl. zero-length + unaligned sizes)
                    # to exercise padding, descending shrinking, and mixed ITGPT.
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                        _slice_selection_chart(val_ch, 21),
                    ]
                    dev = torch.device("cpu")

                    # 1. Greedy & stochastic batched free-run == single-chart AR.
                    for greedy in (True, False):
                        ref_seqs = [
                            evaluation.generate_chart_autoregressive(
                                trained,
                                ch,
                                loaded_exp,
                                device=dev,
                                greedy=greedy,
                                enforce_validity=True,
                                repetition_penalty_base=1.07,
                                seed=100 + idx,
                                precision="fp32",
                            )
                            for idx, ch in enumerate(mixed_charts)
                        ]
                        bat_seqs = evaluation.generate_charts_autoregressive_batched(
                            trained,
                            mixed_charts,
                            loaded_exp,
                            device=dev,
                            batch_size=3,
                            greedy=greedy,
                            enforce_validity=True,
                            repetition_penalty_base=1.07,
                            seed=100,
                            precision="fp32",
                        )
                        for r_seq, b_seq in zip(ref_seqs, bat_seqs, strict=True):
                            np.testing.assert_array_equal(b_seq, r_seq)

                    # 2. evaluate_freerun_charts batch_size=32 vs batch_size=1 parity.
                    fr_ref = evaluation.evaluate_freerun_charts(
                        trained,
                        mixed_charts,
                        loaded_exp,
                        device=dev,
                        batch_size=1,
                        greedy=True,
                        enforce_validity=True,
                        seed=77,
                        precision="auto",
                    )
                    fr_bat = evaluation.evaluate_freerun_charts(
                        trained,
                        mixed_charts,
                        loaded_exp,
                        device=dev,
                        batch_size=32,
                        greedy=True,
                        enforce_validity=True,
                        seed=77,
                        precision="auto",
                    )
                    self.assertEqual(fr_bat["hard_validity"], 1.0)
                    for key in fr_ref:
                        self.assertAlmostEqual(
                            fr_bat[key], fr_ref[key], places=6, msg=key
                        )

                    # 3. Batched K4-TTA & sliding-window ITGPT <= 1e-5 vs single-mode.
                    for blend_mode in ("probs", "logits"):
                        for keep0 in (False, True):
                            bat_k4 = evaluation.predict_chart_logits_k4_tta(
                                trained,
                                val_ch,
                                loaded_exp,
                                device=dev,
                                blend_mode=blend_mode,
                                keep_step0=keep0,
                                ddcl_batch_size=16,
                                itgpt_window_batch_size=2,
                                precision="fp32",
                            )
                            per_mode = [
                                hold_state.mirror_class_distribution(
                                    evaluation.predict_chart_logits(
                                        trained,
                                        val_ch,
                                        loaded_exp,
                                        device=dev,
                                        mirror_mode=m,
                                        ddcl_batch_size=16,
                                        itgpt_window_batch_size=1,
                                        precision="fp32",
                                    ),
                                    m,
                                )
                                for m in constants.MIRROR_MODES
                            ]
                            ref_k4 = evaluation.blend_selection_logits(
                                per_mode,
                                evaluation.normalize_ensemble_weights(4, None),
                                mode=blend_mode,
                            )
                            if keep0:
                                ref_k4[0] = per_mode[0][0]
                            np.testing.assert_allclose(
                                bat_k4, ref_k4, atol=1e-5, rtol=1e-5
                            )

                    # 4. CLI smoke check with --diagnose_freerun --freerun_batch_size.
                    if name == "ddc_batched":
                        out_json = root / "cli_eval.json"
                        rc = selection_eval.main(
                            [
                                "--checkpoint",
                                str(root / name / "best.pt"),
                                "--split",
                                "val",
                                "--device",
                                "cpu",
                                "--precision",
                                "auto",
                                "--freerun_batch_size",
                                "4",
                                "--diagnose_freerun",
                                "--freerun_greedy",
                                "--output_json",
                                str(out_json),
                            ]
                        )
                        self.assertEqual(rc, 0)
                        rep = json.loads(out_json.read_text(encoding="utf-8"))
                        self.assertEqual(
                            rep["freerun_constrained"]["hard_validity"], 1.0
                        )


class RsiSpeedupPr3AndK4RdropTest(unittest.TestCase):
    """Tests for RSI PR #3 (DDCL batching, val prewarm, eval_precision, K4 R-Drop)."""

    def test_ddcl_batch_size_resolution_and_parity(self) -> None:
        """Verify ddcl_batch_size=None resolves cleanly and preserves exact parity."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_ddcl = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=4,
            )
            mc_ddcl = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                lstm_dropout=0.0,
                fc_dims=(16, 16),
                fc_dropout=0.0,
                mert_dim=_SMALL_MERT_DIM,
                ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
            )
            ddcl_dir = root / "ddcl_ckpt"
            trainers.train_selection(
                config.SelectionExperimentConfig(
                    dataset=ds_ddcl,
                    model=mc_ddcl,
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(ddcl_dir),
                        seed=73,
                    ),
                ),
                device="cpu",
                precision="fp32",
            )
            ddcl_model, ddcl_exp, _ = models.load_selection_checkpoint(
                ddcl_dir / "best.pt", device="cpu"
            )
            ddcl_model.eval()
            val_charts = datasets.load_selection_split(ddcl_exp.dataset, split="val")
            chart = val_charts[0]
            cpu_dev = torch.device("cpu")

            d_def = evaluation.predict_chart_logits(
                ddcl_model, chart, ddcl_exp, device=cpu_dev
            )
            d_b4 = evaluation.predict_chart_logits(
                ddcl_model, chart, ddcl_exp, device=cpu_dev, ddcl_batch_size=4
            )
            d_b512 = evaluation.predict_chart_logits(
                ddcl_model, chart, ddcl_exp, device=cpu_dev, ddcl_batch_size=512
            )
            np.testing.assert_allclose(d_def, d_b4, atol=1e-6)
            np.testing.assert_allclose(d_def, d_b512, atol=1e-6)

            k4_def = evaluation.predict_chart_logits_k4_tta(
                ddcl_model, chart, ddcl_exp, device=cpu_dev, keep_step0=True
            )
            k4_512 = evaluation.predict_chart_logits_k4_tta(
                ddcl_model,
                chart,
                ddcl_exp,
                device=cpu_dev,
                ddcl_batch_size=512,
                keep_step0=True,
            )
            np.testing.assert_allclose(k4_def, k4_512, atol=1e-6)

            # Verify evaluate_selection_charts forwards precision cleanly on CPU.
            rep_fp32 = evaluation.evaluate_selection_charts(
                ddcl_model, val_charts, ddcl_exp, device=cpu_dev, precision="fp32"
            )
            rep_auto = evaluation.evaluate_selection_charts(
                ddcl_model, val_charts, ddcl_exp, device=cpu_dev, precision="auto"
            )
            self.assertAlmostEqual(
                rep_fp32["micro"]["loss"], rep_auto["micro"]["loss"], places=6
            )

            # Verify CUDA default batch-size branch (1024) triggers on device.type=="cuda".
            import unittest.mock as _mock

            seen_bs: list[int] = []

            def _record_bs(ch_arg, step_idx_arg, *args, **kwargs):
                seen_bs.append(int(len(step_idx_arg)))
                raise StopIteration()

            fake_cuda = _mock.MagicMock(spec=torch.device)
            fake_cuda.type = "cuda"
            fake_chart = _mock.MagicMock()
            fake_chart.n_steps = 1200
            with (
                _mock.patch.object(
                    evaluation.runtime, "is_tpu_device", return_value=False
                ),
                _mock.patch.object(
                    evaluation, "_resolve_eval_amp_dtype", return_value=None
                ),
                _mock.patch.object(
                    datasets,
                    "build_ddcl_step_examples",
                    side_effect=_record_bs,
                ),
                self.assertRaises(StopIteration),
            ):
                evaluation.predict_chart_logits(
                    ddcl_model, fake_chart, ddcl_exp, device=fake_cuda
                )
            self.assertEqual(seen_bs, [1024])

    def test_k4_batch_mirror_exact_parity_and_k4_rdrop_training(self) -> None:
        """Verify _K4BatchMirror equivariance, k4_rdrop, val prewarm, and run knobs."""
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(eval_ema_from_epoch=0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(save_resume_every_epochs=0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(eval_precision="fp8")

        rc_empty = config.SelectionRunConfig(eval_precision="  ")
        self.assertIsNone(rc_empty.eval_precision)
        rc = config.SelectionRunConfig(
            k4_rdrop=True,
            eval_ema_from_epoch=2,
            save_resume_every_epochs=3,
            eval_precision="AUTO",
        )
        self.assertTrue(rc.k4_rdrop)
        self.assertEqual(rc.eval_ema_from_epoch, 2)
        self.assertEqual(rc.save_resume_every_epochs, 3)
        self.assertEqual(rc.eval_precision, "auto")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=4,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_motif_v3_prev_cont=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            charts = datasets.load_selection_split(ds_cfg, split="val")
            chart = charts[0]
            mirror_helper = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))

            aux0 = datasets.build_aux_features(chart, ds_cfg, mirror_mode=0)
            self.assertIsNotNone(aux0)
            cf0, ct0, cv0 = chart.get_motif_v3_candidates(
                ds_cfg, mirror_mode=0, top_k=ds_cfg.motif_top_k
            )
            self.assertIsNotNone(cf0)
            codes0 = chart.get_mirrored_arrow_codes(0)
            prev0 = np.empty((len(codes0),), dtype=np.int64)
            prev0[0] = constants.START_TOKEN_ID
            if len(codes0) > 1:
                prev0[1:] = codes0[:-1]
            tgt0 = codes0

            for m in (1, 2, 3):
                codes_gt = chart.get_mirrored_arrow_codes(m)
                prev_gt = np.empty((len(codes_gt),), dtype=np.int64)
                prev_gt[0] = constants.START_TOKEN_ID
                if len(codes_gt) > 1:
                    prev_gt[1:] = codes_gt[:-1]
                tgt_gt = codes_gt
                prev_m = mirror_helper.tok_perms[m][
                    torch.from_numpy(prev0).unsqueeze(0)
                ].squeeze(0)
                np.testing.assert_array_equal(prev_m.numpy(), prev_gt)

                tgt_m = mirror_helper.mirror_targets(
                    torch.from_numpy(tgt0).unsqueeze(0), m
                ).squeeze(0)
                np.testing.assert_array_equal(tgt_m.numpy(), tgt_gt)

                aux_gt = datasets.build_aux_features(chart, ds_cfg, mirror_mode=m)
                aux_m = mirror_helper.mirror_aux(
                    torch.from_numpy(aux0).unsqueeze(0), m
                ).squeeze(0)
                np.testing.assert_allclose(aux_m.numpy(), aux_gt, atol=1e-6, rtol=1e-6)

                cf_gt, ct_gt, cv_gt = chart.get_motif_v3_candidates(
                    ds_cfg, mirror_mode=m, top_k=ds_cfg.motif_top_k
                )
                mir_cands = mirror_helper.mirror_motif_cands(
                    {
                        "motif_cand_feats": torch.from_numpy(cf0).unsqueeze(0),
                        "motif_cand_targets": torch.from_numpy(ct0).unsqueeze(0),
                        "motif_cand_valid": torch.from_numpy(cv0).unsqueeze(0),
                    },
                    m,
                )
                np.testing.assert_allclose(
                    mir_cands["motif_cand_feats"].squeeze(0).numpy(),
                    cf_gt,
                    atol=1e-6,
                    rtol=1e-6,
                )
                np.testing.assert_array_equal(
                    mir_cands["motif_cand_targets"].squeeze(0).numpy(), ct_gt
                )
                np.testing.assert_array_equal(
                    mir_cands["motif_cand_valid"].squeeze(0).numpy(), cv_gt
                )

                rng = np.random.default_rng(100 + m)
                orig_logits = torch.from_numpy(
                    rng.standard_normal(
                        (1, len(codes0), constants.N_ARROW_CLASSES)
                    ).astype(np.float32)
                )
                mirrored_logits = orig_logits[..., mirror_helper.cls_perms[m]]
                unmirrored = mirror_helper.unmirror_logits(mirrored_logits, m)
                np.testing.assert_allclose(
                    unmirrored.numpy(), orig_logits.numpy(), atol=1e-6
                )

            dummy_l1 = torch.randn(2, 4, constants.N_ARROW_CLASSES)
            dummy_l2 = torch.randn(2, 4, constants.N_ARROW_CLASSES)
            all_masked = torch.full((2, 4), -100, dtype=torch.long)
            self.assertEqual(
                float(
                    losses.selection_rdrop_kl(
                        dummy_l1, dummy_l2, targets=all_masked, ignore_index=-100
                    ).item()
                ),
                0.0,
            )

            t_dir = root / "teacher_base"
            trainers.train_selection(
                config.SelectionExperimentConfig(
                    dataset=dataclasses.replace(ds_cfg, use_motif_v3_prev_cont=False),
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=16,
                        lstm_layers=1,
                        lstm_dropout=0.0,
                        fc_dims=(16, 16),
                        fc_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(t_dir),
                        seed=81,
                    ),
                ),
                device="cpu",
                precision="fp32",
            )
            teacher_npz = root / "teacher_k4.npz"
            cache_selection_teacher_logits.cache_selection_teacher_logits(
                [t_dir / "best.pt"],
                teacher_npz,
                split="train",
                k4_tta=False,
                device="cpu",
                use_amp=False,
            )

            import unittest.mock as _mock

            orig_eval = evaluation.evaluate_selection_charts
            orig_eval_ema = evaluation.evaluate_selection_charts_with_ema
            orig_prewarm = datasets.precompute_selection_aux

            for m_name, ds_cur, mc_cur in (
                (
                    "ddcl_k4_rdrop",
                    dataclasses.replace(ds_cfg, use_motif_v3_prev_cont=False),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=16,
                        lstm_layers=1,
                        lstm_dropout=0.2,
                        fc_dims=(16, 16),
                        fc_dropout=0.2,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
                (
                    "itgpt_k4_rdrop",
                    ds_cfg,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=16,
                        n_heads=2,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.2,
                        audio_dropout=0.1,
                        use_rvq=False,
                        use_abs_pos=False,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
            ):
                with self.subTest(model=m_name):
                    out_dir = root / m_name
                    eval_precisions: list[str | None] = []
                    prewarm_calls: list[bool] = []

                    def _count_eval(
                        *args,
                        _precs: list[str | None] = eval_precisions,
                        **kwargs,
                    ):
                        _precs.append(kwargs.get("precision"))
                        return orig_eval(*args, **kwargs)

                    def _count_eval_ema(
                        *args,
                        _precs: list[str | None] = eval_precisions,
                        **kwargs,
                    ):
                        _precs.append(kwargs.get("precision"))
                        return orig_eval_ema(*args, **kwargs)

                    def _track_prewarm(
                        charts_arg,
                        ds_arg,
                        _calls: list[bool] = prewarm_calls,
                        **kwargs,
                    ):
                        _calls.append(bool(ds_arg.mirror_augment))
                        self.assertGreater(len(charts_arg), 0)
                        ret = orig_prewarm(charts_arg, ds_arg, **kwargs)
                        self.assertGreater(len(charts_arg[0]._aux_cache), 0)
                        return ret

                    with (
                        _mock.patch.object(
                            evaluation,
                            "evaluate_selection_charts",
                            side_effect=_count_eval,
                        ),
                        _mock.patch.object(
                            evaluation,
                            "evaluate_selection_charts_with_ema",
                            side_effect=_count_eval_ema,
                        ),
                        _mock.patch.object(
                            datasets,
                            "precompute_selection_aux",
                            side_effect=_track_prewarm,
                        ),
                    ):
                        summary = trainers.train_selection(
                            config.SelectionExperimentConfig(
                                dataset=ds_cur,
                                model=mc_cur,
                                run=config.SelectionRunConfig(
                                    epoch=2,
                                    steps_per_epoch=2,
                                    eval_every_epochs=1,
                                    mixed_precision=False,
                                    eval_precision="auto",
                                    rdrop_kl_weight=0.5,
                                    k4_rdrop=True,
                                    kd_teacher_logits_path=str(teacher_npz),
                                    kd_kl_weight=0.5,
                                    ema_decay=0.9,
                                    eval_ema_from_epoch=2,
                                    save_resume_every_epochs=3,
                                    model_output_dir=str(out_dir),
                                    seed=83,
                                ),
                            ),
                            device="cpu",
                            precision="fp32",
                        )

                    self.assertEqual(len(prewarm_calls), 2)
                    self.assertFalse(prewarm_calls[1])
                    self.assertEqual(eval_precisions, ["auto", "auto"])
                    self.assertTrue(np.isfinite(summary["best_val_loss"]))
                    self.assertTrue(np.isfinite(summary["best_ema_val_loss"]))
                    self.assertTrue((out_dir / "best_ema.pt").exists())
                    self.assertTrue((out_dir / "resume_state.pt").exists())


class FullSongCausalMemoryHeadTest(unittest.TestCase):
    """Unit and integration tests for FullSongCausalMemoryHead (PR #4)."""

    def test_causal_song_memory_config_and_unit_causality_k4_incremental(self) -> None:
        """Verify defaults, strict <=1e-6 causality, K4 equivariance, and L=1 KV parity."""
        mc_def = config.SelectionModelConfig()
        self.assertFalse(mc_def.use_causal_song_memory)
        self.assertEqual(mc_def.causal_song_memory_dim, 64)

        exp_ddcl = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="dummy.csv"),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                use_causal_song_memory=True,
                causal_song_memory_dim=32,
            ),
            run=config.SelectionRunConfig(),
        )
        ddcl_mem = models.build_selection_model(exp_ddcl)
        self.assertIsInstance(ddcl_mem, models.DdclSelectionModel)
        self.assertIsNotNone(ddcl_mem.causal_song_memory_head)

        exp_it = dataclasses.replace(
            exp_ddcl,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=32,
                n_heads=4,
                use_causal_song_memory=True,
                causal_song_memory_dim=48,
            ),
        )
        loaded_exp = config.SelectionExperimentConfig.from_dict(exp_it.as_dict())
        self.assertTrue(loaded_exp.model.use_causal_song_memory)
        self.assertEqual(loaded_exp.model.causal_song_memory_dim, 48)

        torch.manual_seed(17)
        head = models.FullSongCausalMemoryHead(
            hidden_dim=16, audio_rhythm_dim=10, mem_dim=24, n_heads=4, dropout=0.0
        )
        head.eval()
        # Make gates active so both context and copy_delta are non-trivial.
        with torch.no_grad():
            head.copy_gate_proj.bias.fill_(1.5)
            head.attn_gate.weight.normal_(std=0.2)

        bs, seq_len = 2, 12
        h = torch.randn(bs, seq_len, 16)
        aud = torch.randn(bs, seq_len, 10)
        arrows = torch.randint(0, constants.N_ARROW_CLASSES, (bs, seq_len))
        prev_toks = torch.full(
            (bs, seq_len), constants.START_TOKEN_ID, dtype=torch.long
        )
        prev_toks[:, 1:] = arrows[:, :-1]

        with torch.no_grad():
            h_out, copy_delta, _ = head(h, aud, prev_toks)
            # Step t=0 attends strictly to null slot -> zero copy bias.
            torch.testing.assert_close(
                copy_delta[:, 0], torch.zeros_like(copy_delta[:, 0]), atol=1e-7, rtol=0
            )
            self.assertGreater(float(copy_delta[:, 1:].abs().max()), 1e-4)

            # 1. Strict causality <= 1e-6 when mutating steps > k (incl. arrow_k!).
            k = 5
            h_fut = h.clone()
            h_fut[:, k + 1 :] += 3.0
            aud_fut = aud.clone()
            aud_fut[:, k + 1 :] -= 2.5
            prev_fut = prev_toks.clone()
            prev_fut[:, k + 1 :] = (
                prev_fut[:, k + 1 :] + 37
            ) % constants.N_ARROW_CLASSES
            h_out_fut, copy_fut, _ = head(h_fut, aud_fut, prev_fut)
            torch.testing.assert_close(
                h_out[:, : k + 1], h_out_fut[:, : k + 1], atol=1e-6, rtol=1e-6
            )
            torch.testing.assert_close(
                copy_delta[:, : k + 1], copy_fut[:, : k + 1], atol=1e-6, rtol=1e-6
            )

            # 2. Exact Klein-4 equivariance across all 4 mirror modes and 256 classes.
            for m in constants.MIRROR_MODES:
                mir_tbl = torch.from_numpy(constants.MIRROR_TABLES[m]).long()
                prev_m = prev_toks.clone()
                prev_m[:, 1:] = mir_tbl[prev_toks[:, 1:]]
                h_out_m, copy_m, _ = head(h, aud, prev_m)
                torch.testing.assert_close(h_out_m, h_out, atol=1e-6, rtol=1e-6)
                expected_copy_m = copy_delta.new_zeros(copy_delta.shape)
                expected_copy_m[:, :, mir_tbl] = copy_delta
                torch.testing.assert_close(
                    copy_m, expected_copy_m, atol=1e-6, rtol=1e-6
                )

            # 3. Incremental L=1 KV-cache parity <= 1e-6 vs full sequence forward.
            mem_state = None
            h_steps: list[torch.Tensor] = []
            c_steps: list[torch.Tensor] = []
            for t in range(seq_len):
                ht, ct, mem_state = head(
                    h[:, t : t + 1],
                    aud[:, t : t + 1],
                    prev_toks[:, t : t + 1],
                    memory_state=mem_state,
                )
                h_steps.append(ht)
                c_steps.append(ct)
            torch.testing.assert_close(
                torch.cat(h_steps, dim=1), h_out, atol=1e-6, rtol=1e-6
            )
            torch.testing.assert_close(
                torch.cat(c_steps, dim=1), copy_delta, atol=1e-6, rtol=1e-6
            )

    def test_causal_song_memory_e2e_ddc_and_itgpt_causality_k4_and_freerun(
        self,
    ) -> None:
        """Train & verify DDC and ITGPT w/ use_causal_song_memory end-to-end."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=32,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            specs = [
                (
                    "ddc_csm",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_dim=16,
                        ddc_step_mert_dropout=0.0,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=24,
                    ),
                ),
                (
                    "itgpt_csm",
                    dataclasses.replace(base_ds, use_motif_v3_prev_cont=True),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=32,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        use_rvq=False,
                        use_abs_pos=True,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=24,
                    ),
                ),
            ]
            for name, ds_cfg, mc_cfg in specs:
                with self.subTest(model=name):
                    exp = config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            model_output_dir=str(root / name),
                        ),
                    )
                    summary = trainers.train_selection(
                        exp, device="cpu", precision="fp32"
                    )
                    self.assertTrue(np.isfinite(summary["best_val_loss"]))
                    trained, loaded_exp, _ = models.load_selection_checkpoint(
                        root / name / "best.pt", device="cpu"
                    )
                    trained.eval()
                    val_ch = datasets.load_selection_split(
                        loaded_exp.dataset, split="val"
                    )[0]
                    n = val_ch.n_steps
                    dev = torch.device("cpu")

                    # 1. Strict causality <= 1e-6 via predict_chart_logits.
                    k = min(8, n // 2)
                    fut_codes = val_ch.arrow_codes.copy()
                    fut_codes[k:] = (fut_codes[k:] + 13) % constants.N_ARROW_CLASSES
                    ch_fut = dataclasses.replace(
                        val_ch,
                        arrow_codes=fut_codes,
                        hold_states=hold_state.compute_causal_hold_states(fut_codes),
                        panel_recency=None,
                        foot_stance=None,
                    )
                    tf_logits = evaluation.predict_chart_logits(
                        trained, val_ch, loaded_exp, device=dev, precision="fp32"
                    )
                    tf_fut = evaluation.predict_chart_logits(
                        trained, ch_fut, loaded_exp, device=dev, precision="fp32"
                    )
                    np.testing.assert_allclose(
                        tf_logits[: k + 1], tf_fut[: k + 1], atol=1e-6, rtol=1e-6
                    )

                    # 2. Teacher-forced vs incremental step-by-step parity <= 1e-5.
                    state = evaluation._init_ensemble_member_state(
                        trained, loaded_exp, val_ch, device=dev
                    )
                    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
                    last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
                    has_active = np.zeros((constants.N_PANELS,), dtype=bool)
                    foot_st = hold_state.FootStanceState()
                    inc_logits = np.zeros_like(tf_logits)
                    for t in range(n):
                        inc_logits[t] = evaluation._step_ensemble_member_logits(
                            state,
                            t,
                            generated=val_ch.arrow_codes[:t],
                            holding=holding,
                            last_active_beat=last_active,
                            has_active=has_active,
                            device=dev,
                            foot_state=foot_st,
                        )
                        code_t = int(val_ch.arrow_codes[t])
                        holding = hold_state.update_hold_state(holding, code_t)
                        last_active, has_active = hold_state.update_panel_recency_state(
                            last_active, has_active, code_t, float(val_ch.beats[t])
                        )
                        foot_st = hold_state.update_foot_stance_state(
                            foot_st,
                            code_t,
                            float(val_ch.beats[t]),
                            float(val_ch.times_sec[t]),
                        )
                    np.testing.assert_allclose(
                        tf_logits, inc_logits, atol=1e-5, rtol=1e-5
                    )

                    # 3. Batched vs unbatched free-run parity (heterogeneous lengths).
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                    ]
                    for greedy in (True, False):
                        ref_seqs = evaluation.generate_charts_autoregressive_batched(
                            trained,
                            mixed_charts,
                            loaded_exp,
                            device=dev,
                            batch_size=1,
                            greedy=greedy,
                            enforce_validity=True,
                            seed=55,
                            precision="fp32",
                        )
                        bat_seqs = evaluation.generate_charts_autoregressive_batched(
                            trained,
                            mixed_charts,
                            loaded_exp,
                            device=dev,
                            batch_size=3,
                            greedy=greedy,
                            enforce_validity=True,
                            seed=55,
                            precision="fp32",
                        )
                        for r_seq, b_seq in zip(ref_seqs, bat_seqs, strict=True):
                            np.testing.assert_array_equal(b_seq, r_seq)
                    fr = evaluation.evaluate_freerun_charts(
                        trained,
                        mixed_charts,
                        loaded_exp,
                        device=dev,
                        batch_size=4,
                        greedy=True,
                        enforce_validity=True,
                    )
                    self.assertEqual(fr["hard_validity"], 1.0)

                    # 4. K4-TTA equivariance.
                    val_lr = dataclasses.replace(
                        val_ch,
                        arrow_codes=hold_state.mirror_arrow_codes(
                            val_ch.arrow_codes, 1
                        ),
                        hold_states=hold_state.mirror_panel_features(
                            val_ch.hold_states, 1
                        ),
                        panel_recency=(
                            hold_state.mirror_panel_features(val_ch.panel_recency, 1)
                            if val_ch.panel_recency is not None
                            else None
                        ),
                        foot_stance=(
                            hold_state.mirror_foot_stance_features(
                                val_ch.foot_stance, 1
                            )
                            if val_ch.foot_stance is not None
                            else None
                        ),
                    )
                    k4_orig = evaluation.predict_chart_logits_k4_tta(
                        trained, val_ch, loaded_exp, device=dev, precision="fp32"
                    )
                    k4_lr = evaluation.predict_chart_logits_k4_tta(
                        trained, val_lr, loaded_exp, device=dev, precision="fp32"
                    )
                    np.testing.assert_allclose(
                        k4_orig,
                        hold_state.mirror_class_distribution(k4_lr, 1),
                        atol=1e-4,
                    )


class DdcBottleneckMertAndBatchedEvalTest(unittest.TestCase):
    """Tests for Breakthrough PR #5: bottlenecked DDC step-MERT & batched val eval."""

    def test_ddc_step_mert_bottleneck_parity_and_roundtrip(self) -> None:
        """Verify bottlenecked step-MERT projection, param savings, grads, and FR."""
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(ddc_step_mert_bottleneck_dim=-1)

        ds_768 = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            data_root=".",
            audio_feature_type="mert",
            audio_radius=3,
            context_len=16,
            use_motif_input=True,
            motif_version=3,
        )
        mc_leg = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=32,
            lstm_layers=1,
            dropout_rate=0.0,
            use_ddc_step_mert=True,
            mert_dim=768,
            ddc_step_mert_dim=128,
            ddc_step_mert_bottleneck_dim=0,
            ddc_step_mert_dropout=0.3,
        )
        m_leg = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_768, model=mc_leg, run=config.SelectionRunConfig()
            )
        )
        self.assertIsInstance(m_leg.step_mert_proj, torch.nn.Linear)
        self.assertIsNotNone(m_leg.step_mert_drop)
        self.assertEqual(
            m_leg.lstm.input_size, constants.BAG_OF_ARROWS_DIM + ds_768.aux_dim + 128
        )

        mc_bn = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=32,
            lstm_layers=1,
            dropout_rate=0.0,
            use_ddc_step_mert=True,
            mert_dim=768,
            ddc_step_mert_dim=128,
            ddc_step_mert_bottleneck_dim=64,
            ddc_step_mert_dropout=0.4,
        )
        m_bn = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_768, model=mc_bn, run=config.SelectionRunConfig()
            )
        )
        self.assertIsInstance(m_bn.step_mert_proj, torch.nn.Sequential)
        self.assertIsNone(m_bn.step_mert_drop)
        # Linear(1536 -> 64) + LayerNorm(64) + GELU + Dropout(0.4) -> 98,496 params (~0.1M).
        self.assertEqual(
            sum(p.numel() for p in m_bn.step_mert_proj.parameters()),
            2 * 768 * 64 + 64 + 2 * 64,
        )
        self.assertEqual(
            m_bn.lstm.input_size, constants.BAG_OF_ARROWS_DIM + ds_768.aux_dim + 64
        )
        self.assertLess(m_bn.lstm.input_size, m_leg.lstm.input_size)

        # Verify causal step-t output invariance when future step audio changes.
        prev_t = torch.randint(0, constants.VOCAB_SIZE, (2, 8))
        aux_t = torch.randn(2, 8, ds_768.aux_dim)
        aud_a = torch.randn(2, 8, 2, 768)
        aud_b = aud_a.clone()
        aud_b[:, 5:, :, :] = torch.randn(2, 3, 2, 768)
        m_bn.eval()
        out_a = m_bn(prev_t, aux_t, step_audio=aud_a)["logits"]
        out_b = m_bn(prev_t, aux_t, step_audio=aud_b)["logits"]
        torch.testing.assert_close(out_a[:, :5], out_b[:, :5], atol=1e-6, rtol=1e-6)

        # Verify backward gradients reach step_mert_proj.
        m_bn.train()
        loss = m_bn(prev_t, aux_t, step_audio=aud_a)["logits"].sum()
        loss.backward()
        proj_grads = [
            p.grad for p in m_bn.step_mert_proj.parameters() if p.grad is not None
        ]
        self.assertGreater(len(proj_grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in proj_grads))

        # Verify full train -> checkpoint save/load -> K4-TTA -> free-run round-trip.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_sm = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=4,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            mc_sm = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=32,
                lstm_layers=1,
                dropout_rate=0.0,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_ddc_step_mert=True,
                mert_dim=_SMALL_MERT_DIM,
                ddc_step_mert_dim=64,
                ddc_step_mert_bottleneck_dim=16,
                ddc_step_mert_dropout=0.4,
            )
            out_dir = root / "ddc_bn"
            summary = trainers.train_selection(
                config.SelectionExperimentConfig(
                    dataset=ds_sm,
                    model=mc_sm,
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=91,
                    ),
                ),
                device="cpu",
                precision="fp32",
            )
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            loaded_m, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            self.assertEqual(loaded_exp.model.ddc_step_mert_bottleneck_dim, 16)
            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            fr = evaluation.evaluate_freerun_charts(
                loaded_m,
                val_charts,
                loaded_exp,
                device=torch.device("cpu"),
                greedy=True,
                enforce_validity=True,
                batch_size=2,
            )
            self.assertEqual(fr["hard_validity"], 1.0)

    def test_evaluate_selection_charts_batched_heterogeneous_parity(self) -> None:
        """Verify batched evaluate_selection_charts matches batch_size=1 within 1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=4,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            specs = [
                (
                    "ddc_bn_eval",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_bottleneck_dim=16,
                        ddc_step_mert_dropout=0.4,
                    ),
                ),
                (
                    "itgpt_eval",
                    dataclasses.replace(base_ds, use_motif_v3_prev_cont=True),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=32,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        use_rvq=False,
                        use_abs_pos=True,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
            ]
            dev = torch.device("cpu")
            for name, ds_cfg, mc_cfg in specs:
                with self.subTest(model=name):
                    out_dir = root / name
                    trainers.train_selection(
                        config.SelectionExperimentConfig(
                            dataset=ds_cfg,
                            model=mc_cfg,
                            run=config.SelectionRunConfig(
                                epoch=1,
                                steps_per_epoch=2,
                                eval_every_epochs=1,
                                mixed_precision=False,
                                model_output_dir=str(out_dir),
                                seed=95,
                            ),
                        ),
                        device="cpu",
                        precision="fp32",
                    )
                    m_eval, exp_eval, _ = models.load_selection_checkpoint(
                        out_dir / "best.pt", device="cpu"
                    )
                    m_eval.eval()
                    val_ch = datasets.load_selection_split(
                        exp_eval.dataset, split="val"
                    )[0]
                    # Heterogeneous lengths: empty (0), short (9, 15), full/long (21, 24)
                    # covering padding, chunked batching, and ITGPT > ctx fallback.
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                        _slice_selection_chart(val_ch, 21),
                    ]
                    for use_k4 in (False, True):
                        rep_ref = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=1,
                        )
                        rep_bat = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=8,
                        )
                        for sec in ("micro", "macro"):
                            for key, ref_val in rep_ref[sec].items():
                                if isinstance(ref_val, int):
                                    self.assertEqual(rep_bat[sec][key], ref_val)
                                else:
                                    self.assertAlmostEqual(
                                        rep_bat[sec][key],
                                        ref_val,
                                        delta=1e-3 if key == "ppl" else 1e-5,
                                    )

    def test_causal_song_memory_with_k4_rdrop_and_batched_eval_parity(self) -> None:
        """Verify FullSongCausalMemoryHead + bottleneck MERT + k4_rdrop + batched eval."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=4,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            for use_biaudio in (False, True):
                with self.subTest(use_biaudio=use_biaudio):
                    out_dir = root / f"ddc_mem_bi{int(use_biaudio)}"
                    mc_cfg = config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.1,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=use_biaudio,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_bottleneck_dim=16,
                        ddc_step_mert_dropout=0.2,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=16,
                    )
                    summary = trainers.train_selection(
                        config.SelectionExperimentConfig(
                            dataset=ds_cfg,
                            model=mc_cfg,
                            run=config.SelectionRunConfig(
                                epoch=2,
                                steps_per_epoch=2,
                                eval_every_epochs=1,
                                mixed_precision=False,
                                rdrop_kl_weight=0.5,
                                k4_rdrop=True,
                                ema_decay=0.9,
                                eval_ema_from_epoch=2,
                                save_resume_every_epochs=2,
                                model_output_dir=str(out_dir),
                                seed=99,
                            ),
                        ),
                        device="cpu",
                        precision="fp32",
                    )
                    self.assertTrue(np.isfinite(summary["best_val_loss"]))
                    self.assertTrue(np.isfinite(summary["best_ema_val_loss"]))

                    m_eval, exp_eval, _ = models.load_selection_checkpoint(
                        out_dir / "best.pt", device="cpu"
                    )
                    m_eval.eval()
                    val_ch = datasets.load_selection_split(
                        exp_eval.dataset, split="val"
                    )[0]
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                        _slice_selection_chart(val_ch, 21),
                    ]
                    dev = torch.device("cpu")
                    for use_k4 in (False, True):
                        rep_ref = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=1,
                        )
                        rep_bat = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=8,
                        )
                        for sec in ("micro", "macro"):
                            for key, ref_val in rep_ref[sec].items():
                                if isinstance(ref_val, int):
                                    self.assertEqual(rep_bat[sec][key], ref_val)
                                else:
                                    self.assertAlmostEqual(
                                        rep_bat[sec][key],
                                        ref_val,
                                        delta=1e-3 if key == "ppl" else 1e-5,
                                    )

    def test_causal_song_memory_bmm_scatter_parity_and_bf16_autocast(self) -> None:
        """Verify bmm matches scatter_add within 1e-6 and runs under CPU bf16 autocast."""
        import unittest.mock as _mock

        torch.manual_seed(123)
        mem = models.FullSongCausalMemoryHead(
            hidden_dim=32, audio_rhythm_dim=12, mem_dim=16, n_heads=4, dropout=0.0
        )
        mem.eval()
        # Include repeated arrow IDs, boundary 0/255, and START_TOKEN_ID in batch.
        prev_toks = torch.tensor(
            [
                [constants.START_TOKEN_ID, 5, 5, 17, 255, 5, 0, 17],
                [constants.START_TOKEN_ID, 12, 12, 12, 4, 200, 12, 4],
            ],
            dtype=torch.long,
        )
        h_seq = torch.randn(2, 8, 32)
        aud_seq = torch.randn(2, 8, 12)
        valid_m = torch.tensor(
            [[True] * 8, [True, True, True, True, True, True, False, False]]
        )

        # Capture real (p_copy, arrow_one_hot) tensors passed to torch.bmm in L=8 & L=1.
        bmm_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
        orig_bmm = torch.bmm

        def _spy_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            bmm_calls.append((a.detach().clone(), b.detach().clone()))
            return orig_bmm(a, b)

        with _mock.patch.object(models.torch, "bmm", side_effect=_spy_bmm):
            _h_out, delta_full, _ = mem(h_seq, aud_seq, prev_toks, valid_mask=valid_m)
            # Incremental L=1 steps (t=0, t=1, t=2).
            _, _, st0 = mem(h_seq[:, 0:1], aud_seq[:, 0:1], prev_toks[:, 0:1])
            _, _, st1 = mem(
                h_seq[:, 1:2], aud_seq[:, 1:2], prev_toks[:, 1:2], memory_state=st0
            )
            _, _, _ = mem(
                h_seq[:, 2:3], aud_seq[:, 2:3], prev_toks[:, 2:3], memory_state=st1
            )

        self.assertEqual(delta_full.dtype, torch.float32)
        self.assertGreaterEqual(len(bmm_calls), 3)
        # Verify exact <= 1e-6 equivalence vs reference scatter_add for full + L=1 calls.
        expected_past = [
            prev_toks[:, 1:],
            prev_toks[:, 1:2],
            prev_toks[:, 1:3],
        ]
        for (p_copy, one_hot), past_arr in zip(bmm_calls, expected_past, strict=True):
            safe_arr = past_arr.clamp(0, constants.N_ARROW_CLASSES - 1)
            ref_scatter = p_copy.new_zeros(
                (p_copy.shape[0], p_copy.shape[1], constants.N_ARROW_CLASSES)
            ).scatter_add(
                -1,
                safe_arr.unsqueeze(1).expand(-1, p_copy.shape[1], -1),
                p_copy,
            )
            actual_bmm = orig_bmm(p_copy, one_hot)
            torch.testing.assert_close(actual_bmm, ref_scatter, atol=1e-6, rtol=1e-6)

        # Verify CPU bfloat16 autocast end-to-end (train, k4_tta=False eval, L=1 free-run).
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_base = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=4,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            bf16_specs = [
                (
                    "ddc_mem_bf16",
                    ds_base,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_bottleneck_dim=16,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=16,
                    ),
                ),
                (
                    "itgpt_mem_bf16",
                    dataclasses.replace(ds_base, use_motif_v3_prev_cont=True),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=32,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        use_rvq=False,
                        use_abs_pos=False,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=16,
                    ),
                ),
            ]
            dev = torch.device("cpu")
            for name, ds_cfg, mc_cfg in bf16_specs:
                with self.subTest(model=name):
                    exp = config.SelectionExperimentConfig(
                        dataset=ds_cfg, model=mc_cfg, run=config.SelectionRunConfig()
                    )
                    m_bf16 = models.build_selection_model(exp)
                    m_bf16.train()
                    val_ch = datasets.load_selection_split(ds_cfg, split="val")[0]
                    n = val_ch.n_steps
                    codes0 = val_ch.get_mirrored_arrow_codes(0)
                    prev0 = np.empty((1, n), dtype=np.int64)
                    prev0[0, 0] = constants.START_TOKEN_ID
                    prev0[0, 1:] = codes0[:-1]
                    aux0 = datasets.build_aux_features(val_ch, ds_cfg, mirror_mode=0)[
                        np.newaxis
                    ]
                    cf0, ct0, cv0 = val_ch.get_motif_v3_candidates(
                        ds_cfg,
                        mirror_mode=0,
                        top_k=config.effective_motif_top_k(ds_cfg, mc_cfg),
                    )
                    if mc_cfg.model_type == constants.MODEL_TYPE_DDC:
                        aud_t = torch.from_numpy(
                            val_ch.get_ddcl_mert_pooled(radius=ds_cfg.audio_radius)[
                                np.newaxis
                            ]
                        )
                    else:
                        aud_t = torch.from_numpy(
                            datasets.gather_step_audio_windows(
                                val_ch.load_song_audio(),
                                val_ch.times_sec,
                                radius=ds_cfg.audio_radius,
                            )[np.newaxis]
                        )
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        out_tr = m_bf16(
                            torch.from_numpy(prev0),
                            torch.from_numpy(aux0),
                            step_audio=aud_t,
                            motif_cand_feats=torch.from_numpy(cf0[np.newaxis]),
                            motif_cand_targets=torch.from_numpy(ct0[np.newaxis]),
                            motif_cand_valid=torch.from_numpy(cv0[np.newaxis]),
                        )
                        loss_tr = out_tr["logits"].sum()
                    loss_tr.backward()
                    self.assertEqual(out_tr["logits"].dtype, torch.float32)
                    self.assertTrue(torch.isfinite(out_tr["logits"]).all())

                    m_bf16.eval()
                    rep_bf16 = evaluation.evaluate_selection_charts(
                        m_bf16,
                        [val_ch],
                        exp,
                        device=dev,
                        k4_tta=False,
                        precision="bf16",
                    )
                    self.assertTrue(np.isfinite(rep_bf16["micro"]["loss"]))

                    if mc_cfg.model_type == constants.MODEL_TYPE_DDC:
                        # Explicit L=1 free-run decoding under CPU bfloat16 autocast.
                        fr_seq = evaluation.generate_chart_autoregressive(
                            m_bf16,
                            val_ch,
                            exp,
                            device=dev,
                            greedy=True,
                            enforce_validity=True,
                            precision="bf16",
                        )
                        self.assertEqual(fr_seq.shape, (n,))


class RsiSpeedupPr6DdclEvalAndCollationTest(unittest.TestCase):
    """Parity tests for flattened DDCL val batching, v3 cache cap, and pre-allocated collation."""

    def test_ddcl_flattened_eval_parity_and_chunk_packing(self) -> None:
        """Verify flattened DDCL val batching matches batch_size=1 within 1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            mert_ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=4,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_prev_cont=True,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            mert_mc = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=32,
                lstm_layers=1,
                lstm_dropout=0.0,
                ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                fc_dims=(32, 32),
                fc_dropout=0.0,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=16,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                mert_dim=_SMALL_MERT_DIM,
            )
            mel_ds = dataclasses.replace(
                mert_ds,
                audio_feature_type="mel",
                use_mert_accent_input=False,
                use_sustain_to_next_input=False,
            )
            mel_mc = dataclasses.replace(
                mert_mc,
                convlstm_filters=(4, 8),
                mert_dim=constants.MERT_DIM,
            )

            dev = torch.device("cpu")
            for tag, ds_cfg, mc_cfg in (
                ("mert", mert_ds, mert_mc),
                ("mel", mel_ds, mel_mc),
            ):
                with self.subTest(audio=tag):
                    exp_eval = config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            model_output_dir=str(root / f"ddcl_{tag}"),
                            seed=103,
                        ),
                    )
                    torch.manual_seed(103)
                    m_eval = models.build_selection_model(exp_eval)
                    m_eval.eval()
                    val_ch = datasets.load_selection_split(
                        exp_eval.dataset, split="val"
                    )[0]
                    # 141 total non-empty steps across 7 charts + 1 empty chart (> 128 CPU chunk).
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                        _slice_selection_chart(val_ch, 21),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 24),
                    ]
                    for use_k4, corr in (
                        (False, constants.GROUNDING_NONE),
                        (True, constants.GROUNDING_NONE),
                        (False, constants.GROUNDING_SHUFFLE),
                    ):
                        rep_ref = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            audio_corruption=corr,
                            seed=77,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=1,
                        )
                        fwd_shapes: list[int] = []
                        orig_forward = m_eval.forward

                        def _spy_forward(
                            *args: Any,
                            _orig: Any = orig_forward,
                            _shapes: list[int] = fwd_shapes,
                            **kwargs: Any,
                        ) -> dict[str, torch.Tensor]:
                            _shapes.append(int(args[0].shape[0]))
                            return _orig(*args, **kwargs)

                        with mock.patch.object(
                            m_eval, "forward", side_effect=_spy_forward
                        ):
                            rep_flat = evaluation.evaluate_selection_charts(
                                m_eval,
                                mixed_charts,
                                exp_eval,
                                device=dev,
                                audio_corruption=corr,
                                seed=77,
                                k4_tta=use_k4,
                                k4_tta_keep_step0=use_k4,
                                precision="fp32",
                                eval_chart_batch_size=16,
                            )
                        expected_fwd = 5 if use_k4 else 2
                        self.assertEqual(len(fwd_shapes), expected_fwd)
                        for sec in ("micro", "macro"):
                            for key, ref_val in rep_ref[sec].items():
                                if isinstance(ref_val, int):
                                    self.assertEqual(rep_flat[sec][key], ref_val)
                                else:
                                    self.assertAlmostEqual(
                                        rep_flat[sec][key],
                                        ref_val,
                                        delta=1e-3 if key == "ppl" else 1e-5,
                                    )

                    # Also verify TPU fixed-shape (128) tail padding path produces exact parity.
                    tpu_shapes: list[int] = []
                    orig_fwd2 = m_eval.forward

                    def _spy_tpu_forward(
                        *args: Any,
                        _orig: Any = orig_fwd2,
                        _shapes: list[int] = tpu_shapes,
                        **kwargs: Any,
                    ) -> dict[str, torch.Tensor]:
                        _shapes.append(int(args[0].shape[0]))
                        return _orig(*args, **kwargs)

                    rep_ref_tpu = evaluation.evaluate_selection_charts(
                        m_eval,
                        mixed_charts,
                        exp_eval,
                        device=dev,
                        k4_tta=True,
                        k4_tta_keep_step0=True,
                        precision="fp32",
                        eval_chart_batch_size=1,
                    )
                    with (
                        mock.patch.object(
                            evaluation.runtime, "is_tpu_device", return_value=True
                        ),
                        mock.patch.object(
                            evaluation.runtime,
                            "compile_for_device",
                            side_effect=lambda mod, *_a, **_kw: mod,
                        ),
                        mock.patch.object(
                            m_eval, "forward", side_effect=_spy_tpu_forward
                        ),
                    ):
                        rep_tpu_flat = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=True,
                            k4_tta_keep_step0=True,
                            precision="fp32",
                            eval_chart_batch_size=16,
                        )
                    self.assertEqual(tpu_shapes, [128, 128, 128, 128, 128])
                    for sec in ("micro", "macro"):
                        for key, ref_val in rep_ref_tpu[sec].items():
                            if isinstance(ref_val, int):
                                self.assertEqual(rep_tpu_flat[sec][key], ref_val)
                            else:
                                self.assertAlmostEqual(
                                    rep_tpu_flat[sec][key],
                                    ref_val,
                                    delta=1e-3 if key == "ppl" else 1e-5,
                                )

    def test_sample_ddcl_and_sequence_batch_fixed_seed_parity_and_v3_cap(self) -> None:
        """Verify pre-allocated batch collation <=1e-6 parity and Motif-v3 prewarm cap."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_mert = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_cache_dtype="float16",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=4,
                mirror_augment=True,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_prev_cont=True,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            ds_mel = dataclasses.replace(
                ds_mert,
                audio_feature_type="mel",
                use_mert_accent_input=False,
                use_sustain_to_next_input=False,
            )

            for tag, ds_cfg, pool_mert in (
                ("mert_pooled", ds_mert, True),
                ("mel_raw", ds_mel, False),
            ):
                with self.subTest(cfg=tag):
                    base_charts = datasets.load_selection_split(ds_cfg, split="train")
                    ch_full = base_charts[0]
                    # Mix full (>= ctx=16) and short (< ctx=16) charts to exercise
                    # both m==1 / m>1 groups and right-padding branches.
                    charts = [ch_full, _slice_selection_chart(ch_full, 9)]
                    kd_rng = np.random.default_rng(31)
                    probs_map = {}
                    for ch in charts:
                        p = kd_rng.uniform(
                            0.1, 1.0, size=(ch.n_steps, constants.N_ARROW_CLASSES)
                        ).astype(np.float32)
                        p /= p.sum(axis=-1, keepdims=True)
                        probs_map[(ch.song_key, ch.difficulty)] = (
                            datasets.TeacherChartDistribution(
                                n_steps=ch.n_steps,
                                probs=p.astype(np.float16),
                            )
                        )
                    bundle = datasets.TeacherKdBundle(
                        charts=probs_map, top_k=0, k4_tta=True
                    )

                    # 1) DDCL batch parity against explicit step-by-step reference.
                    seed = 2026
                    batch_size = 40
                    b_fast = datasets.sample_ddcl_batch(
                        charts,
                        ds_cfg,
                        np.random.default_rng(seed),
                        batch_size=batch_size,
                        include_future_rhythm=True,
                        teacher_bundle=bundle,
                        pool_ddcl_mert=pool_mert,
                    )
                    rng_ref = np.random.default_rng(seed)
                    chart_ids = rng_ref.choice(
                        len(charts), size=batch_size, replace=True
                    )
                    grouped: dict[int, list[int]] = {}
                    for cid in chart_ids:
                        cid_i = int(cid)
                        t = int(rng_ref.integers(0, charts[cid_i].n_steps))
                        grouped.setdefault(cid_i, []).append(t)
                    ref_parts = []
                    for cid_i, steps in grouped.items():
                        mode = int(rng_ref.choice(ds_cfg.mirror_modes))
                        ref_parts.append(
                            datasets.build_ddcl_step_examples(
                                charts[cid_i],
                                np.asarray(steps, dtype=np.int64),
                                ds_cfg,
                                mirror_mode=mode,
                                include_future_rhythm=True,
                                teacher_bundle=bundle,
                                pool_ddcl_mert=pool_mert,
                            )
                        )
                    b_ref = {
                        k: np.concatenate([p[k] for p in ref_parts], axis=0)
                        for k in ref_parts[0]
                    }
                    self.assertEqual(set(b_fast.keys()), set(b_ref.keys()))
                    for k, ref_arr in b_ref.items():
                        if np.issubdtype(ref_arr.dtype, np.floating):
                            np.testing.assert_allclose(
                                b_fast[k], ref_arr, atol=1e-6, rtol=1e-6
                            )
                        else:
                            np.testing.assert_array_equal(b_fast[k], ref_arr)

                    # 2) Sequence batch parity + determinism + short-chart padding sentinels.
                    seq_a = datasets.sample_sequence_batch(
                        charts,
                        ds_cfg,
                        np.random.default_rng(seed),
                        batch_size=24,
                        include_step_audio=True,
                        pool_step_mert=pool_mert,
                        teacher_bundle=bundle,
                    )
                    seq_b = datasets.sample_sequence_batch(
                        charts,
                        ds_cfg,
                        np.random.default_rng(seed),
                        batch_size=24,
                        include_step_audio=True,
                        pool_step_mert=pool_mert,
                        teacher_bundle=bundle,
                    )
                    self.assertEqual(set(seq_a.keys()), set(seq_b.keys()))
                    for k in seq_a:
                        if np.issubdtype(seq_a[k].dtype, np.floating):
                            np.testing.assert_allclose(
                                seq_a[k], seq_b[k], atol=1e-6, rtol=1e-6
                            )
                        else:
                            np.testing.assert_array_equal(seq_a[k], seq_b[k])

                    # Verify short-chart (len=9 < ctx=16) rows have exact right-padding sentinels.
                    short_rows = np.where(~seq_a["valid_mask"][:, -1])[0]
                    self.assertGreater(short_rows.size, 0)
                    r0 = int(short_rows[0])
                    self.assertTrue(
                        np.all(seq_a["prev_tokens"][r0, 9:] == constants.BLANK_TOKEN_ID)
                    )
                    self.assertTrue(np.all(seq_a["targets"][r0, 9:] == -100))
                    self.assertTrue(np.all(seq_a["aux"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["step_audio"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["teacher_probs"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["motif_cand_feats"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["motif_cand_targets"][r0, 9:] == 0))
                    self.assertTrue(np.all(~seq_a["motif_cand_valid"][r0, 9:]))

            # 3) precompute_selection_aux raises v3_cap >= 1_536 MiB when cap_bytes > 0.
            ch_cap = datasets.load_selection_split(ds_mert, split="val")[0]
            ch_cap._aux_cache.clear()
            ch_cap._motif_v3_cand_cache.clear()
            datasets.precompute_selection_aux([ch_cap], ds_mert, max_aux_cache_bytes=0)
            self.assertEqual(len(ch_cap._aux_cache), 0)
            self.assertEqual(len(ch_cap._motif_v3_cand_cache), 0)

            datasets.precompute_selection_aux(
                [ch_cap],
                ds_mert,
                max_aux_cache_bytes=512 * 1024 * 1024,
                max_v3_cache_bytes=None,
            )
            self.assertEqual(len(ch_cap._motif_v3_cand_cache), 4)
            sample_cf = next(iter(ch_cap._motif_v3_cand_cache.values()))[0]
            self.assertEqual(sample_cf.dtype, np.float32)


class EarlyStoppingPatienceTest(unittest.TestCase):
    """Tests for opt-in early_stopping_patience and early_stopping_min_epochs."""

    def test_early_stopping_config_disabled_and_triggered(self) -> None:
        """Verify validation, full-run patience=0 parity, and clean early exit."""
        rc_def = config.SelectionRunConfig()
        self.assertEqual(rc_def.early_stopping_patience, 0)
        self.assertEqual(rc_def.early_stopping_min_epochs, 0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(early_stopping_patience=-1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(early_stopping_min_epochs=-1)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=4,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=16,
                lstm_layers=1,
                dropout_rate=0.0,
            )

            import unittest.mock as _mock

            def _make_report(loss_val: float, acc_val: float) -> dict:
                micro = {
                    "loss": loss_val,
                    "ppl": float(np.exp(loss_val)),
                    "top1_acc": acc_val,
                    "top2_acc": acc_val,
                    "top3_acc": acc_val,
                    "top5_acc": acc_val,
                    "hold_acc": acc_val,
                    "step_acc": acc_val,
                }
                return {"micro": micro, "macro": dict(micro)}

            # 1. early_stopping_patience=0 runs all epochs even when metrics worsen.
            flat_reports = [_make_report(3.0 + 0.1 * i, 0.2) for i in range(10)]
            call_i = [0]

            def _flat_eval(*args, **kwargs):
                rep = flat_reports[min(call_i[0], len(flat_reports) - 1)]
                call_i[0] += 1
                return rep

            out_full = root / "full_run"
            with _mock.patch.object(
                evaluation, "evaluate_selection_charts", side_effect=_flat_eval
            ):
                sum_full = trainers.train_selection(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=4,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            early_stopping_patience=0,
                            model_output_dir=str(out_full),
                            seed=31,
                        ),
                    ),
                    device="cpu",
                    precision="fp32",
                )
            self.assertFalse(sum_full["early_stopped"])
            self.assertEqual(sum_full["epochs_completed"], 4)
            self.assertEqual(call_i[0], 4)
            _, _, last_extra_full = models.load_selection_checkpoint(
                out_full / "last.pt", device="cpu"
            )
            self.assertEqual(last_extra_full["epoch"], 4)

            # 2. early_stopping_patience=2 stops cleanly at Ep 3 (< 6) & saves all artifacts.
            # Ep1 (raw 2.0/0.40, ema 1.9/0.42) -> best;
            # Ep2 (raw 2.1/0.41, ema 2.0/0.40) -> bad #1 (>= min_epochs 2);
            # Ep3 (raw 2.2/0.39, ema 2.1/0.38) -> bad #2 == patience -> stop!
            es_reports = [
                _make_report(2.0, 0.40),
                _make_report(1.9, 0.42),
                _make_report(2.1, 0.41),
                _make_report(2.0, 0.40),
                _make_report(2.2, 0.39),
                _make_report(2.1, 0.38),
            ]
            es_idx = [0]

            def _es_eval(*args, **kwargs):
                rep = es_reports[min(es_idx[0], len(es_reports) - 1)]
                es_idx[0] += 1
                return rep

            def _es_eval_pair(*args, **kwargs):
                return _es_eval(*args, **kwargs), _es_eval(*args, **kwargs)

            out_es = root / "es_run"
            with _mock.patch.object(
                evaluation,
                "evaluate_selection_charts_with_ema",
                side_effect=_es_eval_pair,
            ):
                sum_es = trainers.train_selection(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=6,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            ema_decay=0.9,
                            eval_ema_from_epoch=1,
                            save_resume_every_epochs=10,
                            early_stopping_patience=2,
                            early_stopping_min_epochs=2,
                            model_output_dir=str(out_es),
                            seed=33,
                        ),
                    ),
                    device="cpu",
                    precision="fp32",
                )
            self.assertTrue(sum_es["early_stopped"])
            self.assertEqual(sum_es["epochs_completed"], 3)
            self.assertEqual(es_idx[0], 6)
            for fname in (
                "best.pt",
                "best_acc.pt",
                "best_ema.pt",
                "last.pt",
                "last_ema.pt",
                "resume_state.pt",
                "val_metrics.json",
            ):
                self.assertTrue((out_es / fname).exists(), fname)
            _, _, last_extra_es = models.load_selection_checkpoint(
                out_es / "last.pt", device="cpu"
            )
            self.assertEqual(last_extra_es["epoch"], 3)
            res_state = torch.load(
                out_es / "resume_state.pt", map_location="cpu", weights_only=False
            )
            self.assertEqual(res_state["epoch"], 3)
            self.assertEqual(res_state["es_bad_evals"], 2)

            # 3. Accuracy improvement resets patience even if loss does not improve.
            acc_reports = [
                _make_report(2.0, 0.40),
                _make_report(2.1, 0.45),  # acc improved -> reset!
                _make_report(2.1, 0.44),  # bad #1 -> stop at ep 3 with patience=1
            ]
            acc_idx = [0]

            def _acc_eval(*args, **kwargs):
                rep = acc_reports[min(acc_idx[0], len(acc_reports) - 1)]
                acc_idx[0] += 1
                return rep

            out_acc = root / "acc_reset_run"
            with _mock.patch.object(
                evaluation, "evaluate_selection_charts", side_effect=_acc_eval
            ):
                sum_acc = trainers.train_selection(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=5,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            early_stopping_patience=1,
                            early_stopping_min_epochs=1,
                            model_output_dir=str(out_acc),
                            seed=37,
                        ),
                    ),
                    device="cpu",
                    precision="fp32",
                )
            self.assertTrue(sum_acc["early_stopped"])
            self.assertEqual(sum_acc["epochs_completed"], 3)

    def test_ddc_compact_biaudio_dim_backward_compat_and_config(self) -> None:
        """Verify DDC biaudio_dim=0 backward compat & compact biaudio_dim=128."""
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=16,
            use_hold_state_input=True,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=4,
        )
        mc_def = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=256,
            lstm_layers=2,
            use_biaudio_encoder=True,
            biaudio_layers=2,
            use_ddc_step_mert=True,
            mert_dim=16,
            ddc_step_mert_bottleneck_dim=16,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
        )
        self.assertEqual(mc_def.biaudio_dim, 0)
        run_def = config.SelectionRunConfig()
        exp_def = config.SelectionExperimentConfig(
            dataset=ds_cfg, model=mc_def, run=run_def
        )
        torch.manual_seed(7)
        m_def = models.build_selection_model(exp_def).train()
        assert isinstance(m_def, models.DdcSelectionModel)
        assert m_def.biaudio_encoder is not None
        assert m_def.biaudio_proj is not None
        self.assertEqual(m_def.biaudio_encoder.d_model, 256)
        self.assertEqual(m_def.biaudio_proj.in_features, 256)
        self.assertEqual(m_def.biaudio_proj.out_features, 256)

        mc_compact = dataclasses.replace(mc_def, biaudio_dim=128)
        exp_compact = config.SelectionExperimentConfig.from_dict(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_compact, run=run_def
            ).as_dict()
        )
        self.assertEqual(exp_compact.model.biaudio_dim, 128)
        torch.manual_seed(7)
        m_compact = models.build_selection_model(exp_compact).train()
        assert isinstance(m_compact, models.DdcSelectionModel)
        assert m_compact.biaudio_encoder is not None
        assert m_compact.biaudio_proj is not None
        self.assertEqual(m_compact.biaudio_encoder.d_model, 128)
        self.assertEqual(m_compact.biaudio_proj.in_features, 128)
        self.assertEqual(m_compact.biaudio_proj.out_features, 256)
        self.assertLess(
            sum(p.numel() for p in m_compact.parameters()),
            sum(p.numel() for p in m_def.parameters()),
        )

        prev = torch.randint(0, constants.N_ARROW_CLASSES, (2, 16))
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 16))
        aux = torch.randn(2, 16, ds_cfg.aux_dim)
        step_audio = torch.randn(2, 16, 2, 16)
        out = m_compact(prev, aux, step_audio=step_audio)
        self.assertEqual(out["logits"].shape, (2, 16, constants.N_ARROW_CLASSES))
        out["logits"].reshape(-1, constants.N_ARROW_CLASSES).gather(
            1, targets.reshape(-1, 1)
        ).sum().backward()
        self.assertIsNotNone(m_compact.biaudio_proj.weight.grad)

        c11_path = (
            pathlib.Path(__file__).resolve().parents[2]
            / "configs"
            / "selection"
            / "ddc_mert_allpad_1024u_3l_ctx256_mertbn64_biaudio_causalmem_motifv3plus_futrhythm_k4rdrop_mtp2_ema_kdv4_s42_cos32.json"
        )
        c11_exp = config.SelectionExperimentConfig.from_json(c11_path)
        self.assertEqual(c11_exp.model.biaudio_dim, 128)
        c11_model = models.build_selection_model(c11_exp)
        c11_params = sum(p.numel() for p in c11_model.parameters())
        self.assertLess(c11_params, 28_000_000)


if __name__ == "__main__":
    unittest.main()
