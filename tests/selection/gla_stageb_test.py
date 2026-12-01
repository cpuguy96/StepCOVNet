"""Integration tests for PR #12 Stage-B: gla_hybrid, K4EquivariantHead, and Wave-5 configs."""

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
    evaluation,
    gla_model,
    losses,
    models,
    trainers,
)
from stepcovnet.selection import (
    eval as selection_eval,
)


def _arrow_code(row: str) -> int:
    return int(row, 4)


def _write_two_corpus_dataset(
    root: pathlib.Path,
    *,
    n_steps_short: int = 16,
    n_steps_long: int = 24,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Create a synthetic two-corpus (final_data + literature_fraxtil_orig) dataset."""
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

            rng = np.random.default_rng(300 + idx_i + len(song_id))
            np.save(
                song_dir / f"{song_id}.mert.npy",
                rng.normal(size=(900, 16)).astype(np.float32),
            )
            np.save(
                song_dir / f"{song_id}.ddc_mel.npy",
                rng.normal(size=(900, 80, 3)).astype(np.float32),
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
                songs={"train": 1, "val": 1},
                rows={"train": 1, "val": 1},
            ),
            entries=entries,
        )
        out_path = corpus_root / index_name
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(dataclasses.asdict(idx), fh)
        return out_path

    final_idx = _make_split(
        final_root,
        "itl_pack",
        (("song_fd_tr", "train", n_steps_long), ("song_fd_val", "val", n_steps_short)),
        "training_index.json",
    )
    frax_idx = _make_split(
        frax_root,
        "tsunamix_iii",
        (("song_fx_tr", "train", n_steps_short), ("song_fx_val", "val", n_steps_long)),
        "training_index_standard.json",
    )
    return final_idx, frax_idx


class GlaStageBTest(unittest.TestCase):
    """Integration tests for Stage-B gla_hybrid + K4EquivariantHead wiring."""

    def test_wave5_config_jsons_validate_and_load(self) -> None:
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_dir = repo_root / "configs" / "selection"
        specs = (
            (
                "gla_mert_allpad_large_ctx256_k4eq_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv3_bs24_cos30.json",
                constants.MODEL_TYPE_GLA,
                True,
                0,
                0.0,
                6,
                42,
            ),
            (
                "ddcl_mert_allpad_xl_ctx160_s10_motifv3plus_futrhythm_biaudio_k4rdrop_k4eq_mtp2_poly1_ema_kdv3_cos40.json",
                constants.MODEL_TYPE_DDCL,
                True,
                2,
                1.0,
                8,
                777,
            ),
            (
                "ddc_mert_allpad_1024u_3l_ctx160_mertbn64_causalmem_motifv3plus_futrhythm_k4rdrop_k4eq_mtp2_poly1_ema_kdv3_cos28.json",
                constants.MODEL_TYPE_DDC,
                True,
                2,
                1.0,
                6,
                42,
            ),
            (
                "ddcl_mert_allpad_xl_ctx160_s10_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv3_s123_cos44.json",
                constants.MODEL_TYPE_DDCL,
                False,
                2,
                0.0,
                8,
                123,
            ),
            (
                "gla_mert_allpad_large_ctx256_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv3_s123_bs24_cos30.json",
                constants.MODEL_TYPE_GLA,
                False,
                0,
                0.0,
                6,
                123,
            ),
            (
                "gla_mert_allpad_xl_384d_12l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv3_s777_bs24_cos48.json",
                constants.MODEL_TYPE_GLA,
                False,
                0,
                0.0,
                8,
                777,
            ),
        )
        for fname, exp_type, exp_k4eq, exp_mtp, exp_poly, exp_es, exp_seed in specs:
            exp = config.SelectionExperimentConfig.from_json(cfg_dir / fname)
            self.assertEqual(exp.model.model_type, exp_type)
            self.assertEqual(exp.model.use_k4_equivariant_head, exp_k4eq)
            self.assertEqual(exp.model.mtp_horizons, exp_mtp)
            self.assertAlmostEqual(exp.run.polyloss_eps, exp_poly)
            self.assertEqual(exp.run.early_stopping_patience, exp_es)
            self.assertEqual(exp.run.seed, exp_seed)
            built = models.build_selection_model(exp)
            if exp_type == constants.MODEL_TYPE_GLA:
                self.assertIsInstance(built, gla_model.GlaHybridSelectionModel)
                n_params = sum(p.numel() for p in built.parameters())
                if exp.model.d_model == 256:
                    self.assertGreaterEqual(n_params, 10_000_000)
                    self.assertLessEqual(n_params, 18_000_000)
                else:
                    self.assertGreaterEqual(n_params, 20_000_000)

    def test_k4_equivariant_head_opt_in_across_all_families(self) -> None:
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json", audio_feature_type="none"
        )
        for m_type in (
            constants.MODEL_TYPE_DDC,
            constants.MODEL_TYPE_DDCL,
            constants.MODEL_TYPE_ITGPT,
            constants.MODEL_TYPE_GLA,
        ):
            mc_off = config.SelectionModelConfig(
                model_type=m_type,
                lstm_units=32,
                lstm_layers=1,
                fc_dims=(32, 32),
                d_model=32,
                n_heads=4,
                n_layers=3,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                prophetnet_horizons=1,
                use_k4_equivariant_head=False,
            )
            mc_on = dataclasses.replace(mc_off, use_k4_equivariant_head=True)
            m_off = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds, model=mc_off, run=config.SelectionRunConfig()
                )
            )
            m_on = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds, model=mc_on, run=config.SelectionRunConfig()
                )
            )
            if m_type in (constants.MODEL_TYPE_DDC, constants.MODEL_TYPE_DDCL):
                self.assertIsInstance(m_off.head, torch.nn.Linear)
                self.assertIsInstance(m_on.head, gla_model.K4EquivariantHead)
            else:
                self.assertIsInstance(m_off.heads[0], torch.nn.Linear)
                self.assertIsInstance(m_on.heads[0], gla_model.K4EquivariantHead)

    def test_causality_gla_hybrid_and_ddcl_k4eq_mtp_polyloss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            final_idx, frax_idx = _write_two_corpus_dataset(root)
            ds_gla = config.SelectionDatasetConfig(
                training_index_path=str(final_idx),
                data_root=str(root / "final_data"),
                extra_sources=((str(frax_idx), str(root / "literature_fraxtil_orig")),),
                audio_feature_type="none",
                context_len=16,
                use_motif_input=True,
                motif_version=3,
                use_motif_v3_prev_cont=True,
                use_motif_v3_rhythm_context=True,
                use_future_rhythm_lookahead=True,
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
            )
            mc_gla = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_GLA,
                d_model=32,
                n_heads=4,
                n_layers=3,
                gla_chunk_size=4,
                gla_local_window=8,
                gla_local_every=3,
                dropout_rate=0.0,
                use_aligned_audio_fusion=True,
                use_factored_step_input=True,
                use_itgpt_aux_head_skip=True,
                itgpt_aux_head_skip_dim=16,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=16,
                prophetnet_horizons=1,
                use_k4_equivariant_head=True,
            )
            m_gla = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_gla, model=mc_gla, run=config.SelectionRunConfig()
                )
            )
            m_gla.eval()
            torch.manual_seed(5)
            prev_a = torch.randint(0, constants.VOCAB_SIZE, (2, 12))
            prev_b = prev_a.clone()
            t_cut = 5
            prev_b[:, t_cut + 1 :] = torch.randint(
                0, constants.VOCAB_SIZE, (2, 12 - (t_cut + 1))
            )
            aux_a = torch.randn((2, 12, ds_gla.aux_dim))
            aux_b = aux_a.clone()
            for sl in (
                ds_gla.hold_state_slice,
                ds_gla.panel_recency_slice,
                ds_gla.motif_slice,
                ds_gla.foot_stance_slice,
            ):
                if sl is not None:
                    aux_b[:, t_cut + 1 :, sl[0] : sl[1]] = torch.randn(
                        (2, 12 - (t_cut + 1), sl[1] - sl[0])
                    )
            out_a = m_gla(prev_a, aux_a, return_future=False)
            out_b = m_gla(prev_b, aux_b, return_future=False)
            diff_gla = float(
                (out_a["logits"][:, : t_cut + 1] - out_b["logits"][:, : t_cut + 1])
                .abs()
                .max()
                .item()
            )
            self.assertLessEqual(diff_gla, 1e-6)

            # DDCL causality + K4EquivariantHead + MTP2 + PolyLoss-1 gradients
            ds_ddcl = dataclasses.replace(
                ds_gla,
                audio_feature_type="mel",
                audio_radius=7,
                context_len=8,
                ddcl_audio_steps=4,
            )
            train_charts = datasets.load_selection_split(ds_ddcl, split="train")
            chart = train_charts[0]
            chart_mut = dataclasses.replace(chart)
            t_target = 10
            mut_codes = chart.get_mirrored_arrow_codes(0).copy()
            mut_codes[t_target:] = (
                mut_codes[t_target:] + 19
            ) % constants.N_ARROW_CLASSES
            chart_mut.arrow_codes = mut_codes
            chart_mut._mirrored_codes_cache = {}
            chart_mut._aux_cache = {}

            ex_a = datasets.build_ddcl_step_examples(
                chart,
                np.array([t_target], dtype=np.int64),
                ds_ddcl,
                include_future_rhythm=True,
                mtp_horizons=2,
            )
            ex_b = datasets.build_ddcl_step_examples(
                chart_mut,
                np.array([t_target], dtype=np.int64),
                ds_ddcl,
                include_future_rhythm=True,
                mtp_horizons=2,
            )
            mc_ddcl = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                lstm_dropout=0.0,
                convlstm_filters=(4, 8),
                fc_dims=(32, 32),
                fc_dropout=0.0,
                use_ddcl_future_rhythm=True,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_k4_equivariant_head=True,
                mtp_horizons=2,
            )
            m_ddcl = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_ddcl, model=mc_ddcl, run=config.SelectionRunConfig()
                )
            )
            m_ddcl.eval()
            kw_a = {
                "past_audio": torch.from_numpy(ex_a["past_audio"]),
                "future_audio": torch.from_numpy(ex_a["future_audio"]),
                "future_rhythm": torch.from_numpy(ex_a["future_rhythm"]),
                "motif_cand_feats": torch.from_numpy(ex_a["motif_cand_feats"]),
                "motif_cand_targets": torch.from_numpy(ex_a["motif_cand_targets"]),
                "motif_cand_valid": torch.from_numpy(ex_a["motif_cand_valid"]),
            }
            kw_b = {
                "past_audio": torch.from_numpy(ex_b["past_audio"]),
                "future_audio": torch.from_numpy(ex_b["future_audio"]),
                "future_rhythm": torch.from_numpy(ex_b["future_rhythm"]),
                "motif_cand_feats": torch.from_numpy(ex_b["motif_cand_feats"]),
                "motif_cand_targets": torch.from_numpy(ex_b["motif_cand_targets"]),
                "motif_cand_valid": torch.from_numpy(ex_b["motif_cand_valid"]),
            }
            dout_a = m_ddcl(
                torch.from_numpy(ex_a["prev_tokens"]),
                torch.from_numpy(ex_a["aux"]),
                return_future=True,
                **kw_a,
            )
            dout_b = m_ddcl(
                torch.from_numpy(ex_b["prev_tokens"]),
                torch.from_numpy(ex_b["aux"]),
                return_future=True,
                **kw_b,
            )
            self.assertLessEqual(
                float((dout_a["logits"] - dout_b["logits"]).abs().max().item()), 1e-6
            )
            for fa, fb in zip(
                dout_a["future_logits"], dout_b["future_logits"], strict=True
            ):
                self.assertLessEqual(float((fa - fb).abs().max().item()), 1e-6)

            m_ddcl.train()
            m_ddcl.zero_grad(set_to_none=True)
            loss_tot, _ = losses.compute_selection_loss(
                dout_a["logits"],
                torch.from_numpy(ex_a["targets"]),
                future_logits=dout_a["future_logits"],
                future_targets=torch.from_numpy(ex_a["future_targets"]),
                horizon_weights=[1.0, 0.1, 0.1],
                polyloss_eps=1.0,
            )
            loss_tot.backward()
            assert m_ddcl.mtp_heads is not None
            for h_mod in (m_ddcl.head, *m_ddcl.mtp_heads):
                self.assertIsInstance(h_mod, gla_model.K4EquivariantHead)
                assert h_mod.orbit_weight.grad is not None
                self.assertGreater(
                    float(h_mod.orbit_weight.grad.abs().sum().item()), 0.0
                )

    def test_train_to_eval_pipeline_gla_and_ddcl_with_corpus_breakdown_and_freerun(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            final_idx, frax_idx = _write_two_corpus_dataset(
                root, n_steps_short=16, n_steps_long=22
            )

            # 1) gla_hybrid (use_k4_equivariant_head=True, MERT, BiAudio, MotifV3, CausalMem)
            gla_dir = root / "gla_run"
            gla_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(final_idx),
                    data_root=str(root / "final_data"),
                    extra_sources=(
                        (str(frax_idx), str(root / "literature_fraxtil_orig")),
                    ),
                    audio_feature_type="mert",
                    audio_radius=4,
                    context_len=18,
                    batch_size=2,
                    mirror_augment=True,
                    mirror_modes=(0, 1, 2, 3),
                    use_hold_state_input=True,
                    use_foot_stance_input=True,
                    use_sustain_to_next_input=True,
                    use_motif_input=True,
                    motif_version=3,
                    use_motif_v3_prev_cont=True,
                    use_motif_v3_rhythm_context=True,
                    use_future_rhythm_lookahead=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_GLA,
                    d_model=32,
                    n_heads=4,
                    n_layers=3,
                    n_audio_layers=1,
                    gla_chunk_size=4,
                    gla_local_window=8,
                    gla_local_every=3,
                    dropout_rate=0.0,
                    mert_dim=16,
                    use_rvq=False,
                    use_mert_attack_sustain=True,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    use_itgpt_aux_head_skip=True,
                    itgpt_aux_head_skip_dim=16,
                    use_abs_pos=False,
                    prophetnet_horizons=1,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=16,
                    use_biaudio_encoder=True,
                    biaudio_layers=1,
                    use_causal_song_memory=True,
                    causal_song_memory_dim=16,
                    use_k4_equivariant_head=True,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    rdrop_kl_weight=0.5,
                    k4_rdrop=True,
                    fuse_rdrop_batch=True,
                    mixed_precision=False,
                    model_output_dir=str(gla_dir),
                ),
            )
            gla_sum = trainers.train_selection(gla_exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(gla_sum["best_val_loss"]))
            self.assertTrue((gla_dir / "best.pt").is_file())

            # Verify batched vs single-chart teacher parity on mixed <=ctx and >ctx lengths
            reloaded_gla, _, _ = models.load_selection_checkpoint(
                gla_dir / "best.pt", device="cpu"
            )
            val_charts = datasets.load_selection_split(gla_exp.dataset, split="val")
            rep_bs1 = evaluation.evaluate_selection_charts(
                reloaded_gla,
                val_charts,
                gla_exp,
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=1,
            )
            rep_bs4 = evaluation.evaluate_selection_charts(
                reloaded_gla,
                val_charts,
                gla_exp,
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=4,
            )
            self.assertAlmostEqual(
                float(rep_bs1["micro"]["loss"]),
                float(rep_bs4["micro"]["loss"]),
                places=5,
            )

            gla_eval_dir = gla_dir / "eval_out"
            rc_gla = selection_eval.main(
                [
                    "--checkpoints",
                    str(gla_dir / "best.pt"),
                    "--output_dir",
                    str(gla_eval_dir),
                    "--corpus_breakdown",
                    "--k4_tta",
                    "--k4_tta_keep_step0",
                    "--diagnose_freerun",
                    "--freerun_batch_size",
                    "2",
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                ]
            )
            self.assertEqual(rc_gla, 0)
            gla_report = json.loads((gla_eval_dir / "best.json").read_text("utf-8"))
            self.assertIn("eval", gla_report)
            self.assertIn("k4_tta", gla_report)
            self.assertIn("corpus_breakdown", gla_report)
            self.assertIn("final_data", gla_report["corpus_breakdown"])
            self.assertIn("fraxtil", gla_report["corpus_breakdown"])
            self.assertAlmostEqual(
                float(gla_report["freerun_constrained"]["hard_validity"]), 1.0, places=5
            )

            # 2) ddcl_convlstm (use_k4_equivariant_head=True, mtp_horizons=2, polyloss_eps=1.0)
            ddcl_dir = root / "ddcl_run"
            ddcl_exp = config.SelectionExperimentConfig(
                dataset=dataclasses.replace(
                    gla_exp.dataset,
                    audio_feature_type="mel",
                    audio_radius=7,
                    context_len=8,
                    ddcl_audio_steps=4,
                    batch_size=4,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    lstm_dropout=0.0,
                    convlstm_filters=(4, 8),
                    fc_dims=(32, 32),
                    fc_dropout=0.0,
                    use_ddcl_future_rhythm=True,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=16,
                    use_biaudio_encoder=True,
                    biaudio_layers=1,
                    use_k4_equivariant_head=True,
                    mtp_horizons=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    rdrop_kl_weight=0.5,
                    k4_rdrop=True,
                    fuse_rdrop_batch=True,
                    mtp_loss_weight=0.2,
                    polyloss_eps=1.0,
                    mixed_precision=False,
                    model_output_dir=str(ddcl_dir),
                ),
            )
            ddcl_sum = trainers.train_selection(
                ddcl_exp, device="cpu", precision="fp32"
            )
            self.assertTrue(np.isfinite(ddcl_sum["best_val_loss"]))

            ddcl_eval_dir = ddcl_dir / "eval_out"
            rc_ddcl = selection_eval.main(
                [
                    "--checkpoints",
                    str(ddcl_dir / "best.pt"),
                    "--output_dir",
                    str(ddcl_eval_dir),
                    "--corpus_breakdown",
                    "--k4_tta",
                    "--k4_tta_keep_step0",
                    "--diagnose_freerun",
                    "--freerun_batch_size",
                    "2",
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                ]
            )
            self.assertEqual(rc_ddcl, 0)
            ddcl_report = json.loads((ddcl_eval_dir / "best.json").read_text("utf-8"))
            self.assertIn("eval", ddcl_report)
            self.assertIn("k4_tta", ddcl_report)
            self.assertIn("final_data", ddcl_report["corpus_breakdown"])
            self.assertIn("fraxtil", ddcl_report["corpus_breakdown"])
            self.assertAlmostEqual(
                float(ddcl_report["freerun_constrained"]["hard_validity"]),
                1.0,
                places=5,
            )


if __name__ == "__main__":
    unittest.main()
