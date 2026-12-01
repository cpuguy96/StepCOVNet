"""Unit tests for PR #11: DDC/DDCL Multi-Token Prediction, PolyLoss-1, and Logit Adjustment."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest
from typing import Literal

import numpy as np
import torch

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    losses,
    models,
    trainers,
)


def _arrow_code(row: str) -> int:
    return int(row, 4)


def _write_synthetic_dataset(root: pathlib.Path, *, n_steps: int = 24) -> pathlib.Path:
    """Create a tiny 2-song (1 train, 1 val) selection dataset on disk."""
    entries: list[training_index.TrainingIndexEntry] = []
    base_patterns = [
        ("1000", "0100", "0010", "0001", "2000", "0100", "3000", "1001"),
        ("0001", "0010", "0100", "1000", "0020", "1000", "0030", "0110"),
    ]
    song_splits: tuple[tuple[str, Literal["train", "val"]], ...] = (
        ("song_train", "train"),
        ("song_val", "val"),
    )
    for song_idx, (song_id, split) in enumerate(song_splits):
        song_dir = root / "pack" / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        audio_path = song_dir / f"{song_id}.ogg"
        audio_path.write_bytes(b"")

        pat = base_patterns[song_idx]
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

        rng = np.random.default_rng(100 + song_idx)
        mel = rng.normal(size=(800, 80, 3)).astype(np.float32)
        np.save(song_dir / f"{song_id}.ddc_mel.npy", mel)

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
                num_steps=n_steps,
            )
        )

    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.5,
        created_at="2026-12-01T00:00:00Z",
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


class MtpPolyLossTest(unittest.TestCase):
    """Tests for DDC/DDCL MTP heads, PolyLoss-1, and Logit Adjustment."""

    def test_config_roundtrip_defaults_and_validation(self) -> None:
        mc_default = config.SelectionModelConfig()
        rc_default = config.SelectionRunConfig()
        self.assertEqual(mc_default.mtp_horizons, 0)
        self.assertAlmostEqual(rc_default.mtp_loss_weight, 0.2)
        self.assertEqual(rc_default.polyloss_eps, 0.0)
        self.assertEqual(rc_default.logit_adjust_tau, 0.0)

        legacy_mc = config.SelectionModelConfig.from_dict({})
        legacy_rc = config.SelectionRunConfig.from_dict({})
        self.assertEqual(legacy_mc.mtp_horizons, 0)
        self.assertAlmostEqual(legacy_rc.mtp_loss_weight, 0.2)
        self.assertEqual(legacy_rc.polyloss_eps, 0.0)
        self.assertEqual(legacy_rc.logit_adjust_tau, 0.0)

        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json", audio_feature_type="none"
        )
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC, mtp_horizons=3
        )
        rc = config.SelectionRunConfig(
            mtp_loss_weight=0.35, polyloss_eps=1.5, logit_adjust_tau=0.25
        )
        exp = config.SelectionExperimentConfig(dataset=ds, model=mc, run=rc)
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "exp.json"
            exp.to_json(p)
            loaded = config.SelectionExperimentConfig.from_json(p)
        self.assertEqual(loaded.model.mtp_horizons, 3)
        self.assertAlmostEqual(loaded.run.mtp_loss_weight, 0.35)
        self.assertAlmostEqual(loaded.run.polyloss_eps, 1.5)
        self.assertAlmostEqual(loaded.run.logit_adjust_tau, 0.25)

        with self.assertRaises(ValueError):
            config.SelectionModelConfig(mtp_horizons=-1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(mtp_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(polyloss_eps=-0.1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(logit_adjust_tau=-0.1)

    def test_polyloss_zero_bit_exact_and_positive_formula(self) -> None:
        torch.manual_seed(7)
        for shape in (
            (3, 9, constants.N_ARROW_CLASSES),
            (12, constants.N_ARROW_CLASSES),
        ):
            logits_ref = torch.randn(shape, dtype=torch.float32, requires_grad=True)
            logits_poly0 = logits_ref.detach().clone().requires_grad_(True)
            targets = torch.randint(0, constants.N_ARROW_CLASSES, shape[:-1])
            targets[..., -2:] = -100

            ce_ref = losses.selection_cross_entropy(logits_ref, targets)
            ce_poly0 = losses.selection_cross_entropy(
                logits_poly0, targets, polyloss_eps=0.0
            )
            self.assertTrue(torch.equal(ce_ref, ce_poly0))

            ce_ref.backward()
            ce_poly0.backward()
            assert logits_ref.grad is not None and logits_poly0.grad is not None
            self.assertTrue(torch.equal(logits_ref.grad, logits_poly0.grad))

            tot_0, s0_0 = losses.compute_selection_loss(
                logits_ref.detach(), targets, polyloss_eps=0.0
            )
            self.assertTrue(torch.equal(tot_0, s0_0))
            self.assertTrue(torch.equal(tot_0, ce_ref.detach()))

        # Verify positive polyloss_eps matches CE + eps * mean_valid(1 - p_target)
        logits = torch.randn((2, 6, constants.N_ARROW_CLASSES), requires_grad=True)
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 6))
        targets[:, -1] = -100
        eps = 1.25
        tot_p, s0_p = losses.compute_selection_loss(logits, targets, polyloss_eps=eps)
        valid = targets != -100
        probs = torch.softmax(logits.detach(), dim=-1)
        p_t = probs.gather(-1, torch.where(valid, targets, 0).unsqueeze(-1)).squeeze(-1)
        expected_poly = s0_p.detach() + eps * (1.0 - p_t[valid]).mean()
        self.assertLessEqual(float((tot_p - expected_poly).abs().item()), 1e-6)

        tot_p.backward()
        assert logits.grad is not None
        self.assertEqual(float(logits.grad[:, -1, :].abs().max().item()), 0.0)

        # All-ignored targets return zero without NaN
        all_pad = torch.full((2, 4), -100, dtype=torch.long)
        logits_pad = torch.randn((2, 4, constants.N_ARROW_CLASSES), requires_grad=True)
        loss_pad = losses.selection_cross_entropy(logits_pad, all_pad, polyloss_eps=1.0)
        self.assertEqual(float(loss_pad.item()), 0.0)
        loss_pad.backward()
        assert logits_pad.grad is not None
        self.assertEqual(float(logits_pad.grad.abs().max().item()), 0.0)

    def test_logit_adjust_prior_k4_invariant_and_unadjusted_step0_ce(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_path = _write_synthetic_dataset(pathlib.Path(tmp))
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=tmp,
                audio_feature_type="none",
            )
            train_charts = datasets.load_selection_split(ds_cfg, split="train")
            log_prior = losses.compute_selection_class_log_prior(
                train_charts, mirror_modes=(0, 1, 2, 3)
            )

        self.assertEqual(tuple(log_prior.shape), (constants.N_ARROW_CLASSES,))
        self.assertTrue(torch.isfinite(log_prior).all().item())
        self.assertAlmostEqual(float(log_prior.exp().sum().item()), 1.0, places=5)
        for m in (1, 2, 3):
            perm = torch.tensor(constants.MIRROR_TABLES[m], dtype=torch.long)
            diff = float((log_prior - log_prior[perm]).abs().max().item())
            self.assertLessEqual(diff, 1e-6)

        logits = torch.randn((3, 5, constants.N_ARROW_CLASSES), requires_grad=True)
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (3, 5))
        bias = log_prior * 0.25
        tot_la, s0_la = losses.compute_selection_loss(
            logits, targets, polyloss_eps=0.5, logit_bias=bias
        )
        raw_ce = losses.selection_cross_entropy(logits.detach(), targets)
        self.assertEqual(float((s0_la - raw_ce).abs().item()), 0.0)

        logits_ref = (logits.detach() + bias).requires_grad_(True)
        expected_tot = losses.selection_cross_entropy(
            logits_ref, targets, polyloss_eps=0.5
        )
        self.assertLessEqual(float((tot_la - expected_tot).abs().item()), 1e-6)

    def test_ddc_mtp_strict_causality_and_gradients(self) -> None:
        torch.manual_seed(11)
        m_off = models.DdcSelectionModel(
            aux_dim=6, lstm_units=32, lstm_layers=2, dropout_rate=0.0, mtp_horizons=0
        )
        self.assertIsNone(m_off.mtp_heads)
        self.assertNotIn(
            "future_logits",
            m_off(torch.zeros((2, 8), dtype=torch.long), torch.zeros((2, 8, 6))),
        )

        m = models.DdcSelectionModel(
            aux_dim=6, lstm_units=32, lstm_layers=2, dropout_rate=0.0, mtp_horizons=2
        )
        m.eval()
        prev_a = torch.randint(0, constants.VOCAB_SIZE, (2, 12))
        prev_b = prev_a.clone()
        t_cut = 5
        prev_b[:, t_cut + 1 :] = torch.randint(
            0, constants.VOCAB_SIZE, (2, 12 - (t_cut + 1))
        )
        aux_a = torch.randn((2, 12, 6))
        aux_b = aux_a.clone()
        aux_b[:, t_cut + 1 :, :] = torch.randn((2, 12 - (t_cut + 1), 6))

        # Eval default return_future=False omits future_logits
        self.assertNotIn("future_logits", m(prev_a, aux_a))

        out_a = m(prev_a, aux_a, return_future=True)
        out_b = m(prev_b, aux_b, return_future=True)
        self.assertEqual(len(out_a["future_logits"]), 2)
        self.assertLessEqual(
            float(
                (out_a["logits"][:, : t_cut + 1] - out_b["logits"][:, : t_cut + 1])
                .abs()
                .max()
                .item()
            ),
            1e-6,
        )
        for fut_a, fut_b in zip(
            out_a["future_logits"], out_b["future_logits"], strict=True
        ):
            self.assertEqual(tuple(fut_a.shape), (2, 12, constants.N_ARROW_CLASSES))
            diff = float(
                (fut_a[:, : t_cut + 1] - fut_b[:, : t_cut + 1]).abs().max().item()
            )
            self.assertLessEqual(diff, 1e-6)

        m.train()
        m.zero_grad(set_to_none=True)
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 12))
        out = m(prev_a, aux_a, return_future=True)
        t_loss, s0_loss = losses.compute_selection_loss(
            out["logits"],
            targets,
            future_logits=out["future_logits"],
            horizon_weights=[1.0, 0.1, 0.1],
            polyloss_eps=1.0,
        )
        self.assertGreater(float(t_loss.item()), float(s0_loss.item()))
        t_loss.backward()
        assert m.mtp_heads is not None
        self.assertGreater(float(m.head.weight.grad.abs().sum().item()), 0.0)
        for head in m.mtp_heads:
            assert head.weight.grad is not None
            self.assertGreater(float(head.weight.grad.abs().sum().item()), 0.0)

    def test_ddcl_mtp_future_targets_causality_and_gradients(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_path = _write_synthetic_dataset(pathlib.Path(tmp), n_steps=20)
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=tmp,
                audio_feature_type="none",
                context_len=8,
                ddcl_audio_steps=4,
                batch_size=4,
                mirror_augment=True,
                mirror_modes=(0, 1, 2, 3),
            )
            train_charts = datasets.load_selection_split(ds_cfg, split="train")
            chart = train_charts[0]

            ex_off = datasets.build_ddcl_step_examples(
                chart, np.array([5, 18, 19], dtype=np.int64), ds_cfg, mtp_horizons=0
            )
            self.assertNotIn("future_targets", ex_off)

            ex = datasets.build_ddcl_step_examples(
                chart,
                np.array([5, 18, 19], dtype=np.int64),
                ds_cfg,
                mirror_mode=2,
                mtp_horizons=2,
            )
            codes_m2 = chart.get_mirrored_arrow_codes(2)
            np.testing.assert_array_equal(
                ex["future_targets"],
                np.array(
                    [
                        [codes_m2[6], codes_m2[7]],
                        [codes_m2[19], -100],
                        [-100, -100],
                    ],
                    dtype=np.int64,
                ),
            )

            # Causality check: mutating target steps >= t does not affect step t inputs/future_logits
            chart_mut = dataclasses.replace(chart)
            t_target = 10
            orig_codes = chart.get_mirrored_arrow_codes(0).copy()
            mut_codes = orig_codes.copy()
            mut_codes[t_target:] = (
                mut_codes[t_target:] + 17
            ) % constants.N_ARROW_CLASSES
            chart_mut.arrow_codes = mut_codes
            chart_mut._mirrored_codes_cache = {}
            chart_mut._aux_cache = {}

            ex_a = datasets.build_ddcl_step_examples(
                chart, np.array([t_target], dtype=np.int64), ds_cfg, mtp_horizons=2
            )
            ex_b = datasets.build_ddcl_step_examples(
                chart_mut, np.array([t_target], dtype=np.int64), ds_cfg, mtp_horizons=2
            )
            np.testing.assert_array_equal(ex_a["prev_tokens"], ex_b["prev_tokens"])
            np.testing.assert_allclose(ex_a["aux"], ex_b["aux"], atol=1e-6)

            mc = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                lstm_dropout=0.0,
                fc_dims=(32, 16),
                fc_dropout=0.0,
                mtp_horizons=2,
            )
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
            model = models.build_selection_model(exp)
            model.eval()
            out_eval = model(
                torch.from_numpy(ex_a["prev_tokens"]),
                torch.from_numpy(ex_a["aux"]),
            )
            self.assertNotIn("future_logits", out_eval)

            out_a = model(
                torch.from_numpy(ex_a["prev_tokens"]),
                torch.from_numpy(ex_a["aux"]),
                return_future=True,
            )
            out_b = model(
                torch.from_numpy(ex_b["prev_tokens"]),
                torch.from_numpy(ex_b["aux"]),
                return_future=True,
            )
            for fa, fb in zip(
                out_a["future_logits"], out_b["future_logits"], strict=True
            ):
                self.assertLessEqual(float((fa - fb).abs().max().item()), 1e-6)

            model.train()
            batch = datasets.sample_ddcl_batch(
                train_charts,
                ds_cfg,
                np.random.default_rng(123),
                batch_size=6,
                mtp_horizons=2,
            )
            self.assertEqual(tuple(batch["future_targets"].shape), (6, 2))
            model.zero_grad(set_to_none=True)
            out = model(
                torch.from_numpy(batch["prev_tokens"]),
                torch.from_numpy(batch["aux"]),
                return_future=True,
            )
            loss_tot, _ = losses.compute_selection_loss(
                out["logits"],
                torch.from_numpy(batch["targets"]),
                future_logits=out["future_logits"],
                future_targets=torch.from_numpy(batch["future_targets"]),
                horizon_weights=[1.0, 0.1, 0.1],
                polyloss_eps=1.0,
            )
            loss_tot.backward()
            assert model.mtp_heads is not None
            self.assertGreater(float(model.head.weight.grad.abs().sum().item()), 0.0)
            for head in model.mtp_heads:
                assert head.weight.grad is not None
                self.assertGreater(float(head.weight.grad.abs().sum().item()), 0.0)

    def test_train_selection_smoke_ddc_and_ddcl_mtp_polyloss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_dataset(root, n_steps=20)

            ddc_dir = root / "ddc_mtp"
            ddc_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=12,
                    batch_size=2,
                    mirror_augment=True,
                    mirror_modes=(0, 1, 2, 3),
                    use_hold_state_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=16,
                    lstm_layers=1,
                    dropout_rate=0.0,
                    mtp_horizons=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    mtp_loss_weight=0.2,
                    polyloss_eps=1.0,
                    logit_adjust_tau=0.25,
                    model_output_dir=str(ddc_dir),
                ),
            )
            sum_ddc = trainers.train_selection(ddc_exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(sum_ddc["best_val_loss"]))
            self.assertTrue((ddc_dir / "best.pt").is_file())
            reloaded_ddc, reloaded_exp, _extra = models.load_selection_checkpoint(
                ddc_dir / "best.pt", device="cpu"
            )
            self.assertEqual(reloaded_exp.model.mtp_horizons, 2)
            self.assertIsNotNone(reloaded_ddc.mtp_heads)

            ddcl_dir = root / "ddcl_mtp"
            ddcl_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="mel",
                    audio_radius=7,
                    context_len=8,
                    ddcl_audio_steps=4,
                    batch_size=4,
                    mirror_augment=True,
                    mirror_modes=(0, 1, 2, 3),
                    use_hold_state_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    lstm_dropout=0.0,
                    convlstm_filters=(4, 8),
                    fc_dims=(32, 16),
                    fc_dropout=0.0,
                    mtp_horizons=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    rdrop_kl_weight=0.5,
                    k4_rdrop=True,
                    fuse_rdrop_batch=True,
                    mtp_loss_weight=0.2,
                    polyloss_eps=1.0,
                    logit_adjust_tau=0.25,
                    model_output_dir=str(ddcl_dir),
                ),
            )
            sum_ddcl = trainers.train_selection(
                ddcl_exp, device="cpu", precision="fp32"
            )
            self.assertTrue(np.isfinite(sum_ddcl["best_val_loss"]))
            self.assertTrue((ddcl_dir / "best.pt").is_file())


if __name__ == "__main__":
    unittest.main()
