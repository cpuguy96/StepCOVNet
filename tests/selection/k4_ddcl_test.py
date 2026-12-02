"""Unit & integration tests for PR #33: k4_ddcl 7th orthogonal family."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import sys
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
    k4_ddcl_model,
    models,
    trainers,
)
from stepcovnet.selection import eval as selection_eval


def _arrow_code(row: str) -> int:
    return int(row, 4)


def _make_ddcl_dataset_cfg(**overrides: object) -> config.SelectionDatasetConfig:
    params: dict[str, object] = {
        "training_index_path": "unused.json",
        "audio_feature_type": constants.AUDIO_TYPE_MERT,
        "audio_radius": 2,
        "context_len": 10,
        "ddcl_audio_steps": 4,
        "ddcl_target_steps": 4,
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
    n_steps_short: int = 10,
    n_steps_long: int = 16,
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

            rng = np.random.default_rng(900 + idx_i + len(song_id))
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


class K4StreamDdclTest(unittest.TestCase):
    """Verify k4_ddcl validation, causality, K4 equivariance, k_tgt parity, & e2e."""

    def test_k4_ddcl_validation_causality_equivariance_ktgt_and_amp(self) -> None:
        """Verify <=1e-6 causality, <2e-5 K4 equiv, k_tgt=1/4 parity, & bf16/fp32."""
        for bad_kw in (
            {"lstm_units": 66, "fc_dims": (64, 32)},
            {"lstm_units": 12, "fc_dims": (64, 32)},
            {"lstm_units": 64, "fc_dims": (66, 32)},
            {"lstm_units": 64, "fc_dims": (64, 14)},
        ):
            with self.assertRaises(ValueError):
                config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_K4_DDCL, **bad_kw
                )

        ds_cfg = _make_ddcl_dataset_cfg()
        torch.manual_seed(33)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            lstm_units=128,
            lstm_layers=2,
            lstm_dropout=0.0,
            fc_dims=(64, 32),
            fc_dropout=0.0,
            use_bag_of_arrows=True,
            use_ddcl_future_rhythm=True,
            use_ddcl_target_aux_skip=True,
            ddcl_target_aux_skip_dim=16,
            mert_dim=16,
            ddcl_mert_hidden_dim=32,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
            mtp_horizons=2,
            dropout_rate=0.0,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, k4_ddcl_model.K4StreamDdclSelectionModel)
        self.assertEqual(model.lstm_stream_dim, 32)
        self.assertEqual(model.fc0_stream_dim, 16)
        self.assertEqual(model.fc1_stream_dim, 8)

        b, ctx_len, k_tgt, s_aud, k_cap = 2, ds_cfg.context_len, 4, 4, 4
        cand_dim = constants.MOTIF_V3_CAND_PLUS_DIM
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, ctx_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, ctx_len, ds_cfg.aux_dim)
        past_audio = torch.randn(b, k_tgt, s_aud, 2, 16)
        future_audio = torch.randn(b, k_tgt, s_aud, 2, 16)
        future_rhythm = torch.randn(b, k_tgt, s_aud, constants.DDCL_FUTURE_RHYTHM_DIM)
        cf = torch.randn(b, k_tgt, k_cap, cand_dim)
        cf[..., 0] = 1.0
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, k_tgt, k_cap))
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
        ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
        cv = torch.ones((b, k_tgt, k_cap), dtype=torch.bool)

        with torch.no_grad():
            out4 = model(
                prev_tokens,
                aux,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                return_future=True,
                target_steps=k_tgt,
            )
            out1 = model(
                prev_tokens,
                aux,
                past_audio=past_audio[:, -1],
                future_audio=future_audio[:, -1],
                future_rhythm=future_rhythm[:, -1],
                motif_cand_feats=cf[:, -1],
                motif_cand_targets=ct[:, -1],
                motif_cand_valid=cv[:, -1],
                return_future=True,
                target_steps=1,
            )

        # 1) k_tgt=1 vs k_tgt=4 exact parity <= 1e-5.
        self.assertEqual(out4["logits"].shape, (b, k_tgt, constants.N_ARROW_CLASSES))
        self.assertEqual(out1["logits"].shape, (b, constants.N_ARROW_CLASSES))
        self.assertLessEqual(
            float((out4["logits"][:, -1, :] - out1["logits"]).abs().max().item()), 1e-5
        )
        for fl4, fl1 in zip(out4["future_logits"], out1["future_logits"], strict=True):
            self.assertLessEqual(float((fl4[:, -1, :] - fl1).abs().max().item()), 1e-5)

        # 2) Strict causality <= 1e-6:
        # 2a) With BiAudio active, mutating future chart label / causal aux / cands leaves [:k_tgt-1] untouched.
        prev_mut = prev_tokens.clone()
        prev_mut[:, -1] = (prev_mut[:, -1] + 7) % constants.N_ARROW_CLASSES
        aux_causal_mut = aux.clone()
        non_audio_cols = [
            i for i in range(ds_cfg.aux_dim) if i not in ds_cfg.audio_aux_indices
        ]
        aux_causal_mut[:, -1, non_audio_cols] += 1.5
        cf_mut = cf.clone()
        cf_mut[:, -1] = torch.randn_like(cf_mut[:, -1])
        cf_mut[:, -1, :, 0] = 1.0
        with torch.no_grad():
            out4_mut = model(
                prev_mut,
                aux_causal_mut,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                motif_cand_feats=cf_mut,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                target_steps=k_tgt,
            )
        self.assertLessEqual(
            float(
                (out4_mut["logits"][:, :-1, :] - out4["logits"][:, :-1, :])
                .abs()
                .max()
                .item()
            ),
            1e-6,
        )

        # 2b) With BiAudio disabled, mutating ALL tensors at slot -1 leaves [:k_tgt-1] untouched.
        m_nobiaudio = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=dataclasses.replace(mc, use_biaudio_encoder=False),
                run=config.SelectionRunConfig(),
            )
        ).eval()
        with torch.no_grad():
            base_nb = m_nobiaudio(
                prev_tokens,
                aux,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                target_steps=k_tgt,
            )["logits"]
            aux_full_mut = aux.clone()
            aux_full_mut[:, -1, :] += 2.0
            pa_mut = past_audio.clone()
            pa_mut[:, -1] += 1.0
            fa_mut = future_audio.clone()
            fa_mut[:, -1] += 1.0
            fr_mut = future_rhythm.clone()
            fr_mut[:, -1] += 1.0
            mut_nb = m_nobiaudio(
                prev_mut,
                aux_full_mut,
                past_audio=pa_mut,
                future_audio=fa_mut,
                future_rhythm=fr_mut,
                motif_cand_feats=cf_mut,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                target_steps=k_tgt,
            )["logits"]
        self.assertLessEqual(
            float((mut_nb[:, :-1, :] - base_nb[:, :-1, :]).abs().max().item()), 1e-6
        )

        # 3) Exact K4 equivariance < 2e-5 across all m in {0, 1, 2, 3} for k_tgt=4 & k_tgt=1.
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))
        tta4 = out4["logits"].clone() * 0.0
        tta1 = out1["logits"].clone() * 0.0
        for m in constants.MIRROR_MODES:
            if m == 0:
                p_m, a_m, cf_m, ct_m = prev_tokens, aux, cf, ct
                cls_perm = torch.arange(constants.N_ARROW_CLASSES, dtype=torch.long)
            else:
                p_m = mirror.tok_perms[m][prev_tokens]
                a_m = mirror.mirror_aux(aux, m)
                cands_m = mirror.mirror_motif_cands(
                    {"motif_cand_feats": cf, "motif_cand_targets": ct}, m
                )
                cf_m = cands_m["motif_cand_feats"]
                ct_m = cands_m["motif_cand_targets"]
                cls_perm = mirror.cls_perms[m]
            with torch.no_grad():
                out4_m = model(
                    p_m,
                    a_m,
                    past_audio=past_audio,
                    future_audio=future_audio,
                    future_rhythm=future_rhythm,
                    motif_cand_feats=cf_m,
                    motif_cand_targets=ct_m,
                    motif_cand_valid=cv,
                    return_future=True,
                    target_steps=k_tgt,
                )
                out1_m = model(
                    p_m,
                    a_m,
                    past_audio=past_audio[:, -1],
                    future_audio=future_audio[:, -1],
                    future_rhythm=future_rhythm[:, -1],
                    motif_cand_feats=cf_m[:, -1],
                    motif_cand_targets=ct_m[:, -1],
                    motif_cand_valid=cv[:, -1],
                    return_future=True,
                    target_steps=1,
                )
            unm4 = out4_m["logits"][..., cls_perm]
            unm1 = out1_m["logits"][..., cls_perm]
            self.assertLess(float((unm4 - out4["logits"]).abs().max().item()), 2e-5)
            self.assertLess(float((unm1 - out1["logits"]).abs().max().item()), 2e-5)
            for fl4_m, fl4_0 in zip(
                out4_m["future_logits"], out4["future_logits"], strict=True
            ):
                self.assertLess(
                    float((fl4_m[..., cls_perm] - fl4_0).abs().max().item()), 2e-5
                )
            tta4 = tta4 + unm4 * 0.25
            tta1 = tta1 + unm1 * 0.25
        self.assertLess(float((tta4 - out4["logits"]).abs().max().item()), 2e-5)
        self.assertLess(float((tta1 - out1["logits"]).abs().max().item()), 2e-5)

        # 4) Mel ConvLSTM + use_bag_of_arrows=False K4 equivariance check.
        ds_mel = _make_ddcl_dataset_cfg(
            audio_feature_type=constants.AUDIO_TYPE_MEL,
            audio_radius=3,
        )
        mc_mel = dataclasses.replace(
            mc, use_bag_of_arrows=False, convlstm_filters=(4, 8)
        )
        m_mel = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_mel, model=mc_mel, run=config.SelectionRunConfig()
            )
        ).eval()
        win_mel = 2 * ds_mel.audio_radius + 1
        pa_mel = torch.randn(b, s_aud, win_mel, constants.MEL_N_MELS, 3)
        fa_mel = torch.randn(b, s_aud, win_mel, constants.MEL_N_MELS, 3)
        mir_mel = trainers._K4BatchMirror(ds_mel, torch.device("cpu"))
        with torch.no_grad():
            ref_mel = m_mel(
                prev_tokens,
                aux,
                past_audio=pa_mel,
                future_audio=fa_mel,
                future_rhythm=future_rhythm[:, -1],
                motif_cand_feats=cf[:, -1],
                motif_cand_targets=ct[:, -1],
                motif_cand_valid=cv[:, -1],
            )["logits"]
            c_m1 = mir_mel.mirror_motif_cands(
                {"motif_cand_feats": cf[:, -1], "motif_cand_targets": ct[:, -1]}, 1
            )
            m1_mel = m_mel(
                mir_mel.tok_perms[1][prev_tokens],
                mir_mel.mirror_aux(aux, 1),
                past_audio=pa_mel,
                future_audio=fa_mel,
                future_rhythm=future_rhythm[:, -1],
                motif_cand_feats=c_m1["motif_cand_feats"],
                motif_cand_targets=c_m1["motif_cand_targets"],
                motif_cand_valid=cv[:, -1],
            )["logits"][..., mir_mel.cls_perms[1]]
        self.assertLess(float((m1_mel - ref_mel).abs().max().item()), 2e-5)

        # 5) Finite fp32 & bfloat16 fwd+bwd across every parameter.
        model.train()
        for dtype in (torch.float32, torch.bfloat16):
            model.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cpu", dtype=dtype, enabled=(dtype == torch.bfloat16)
            ):
                out_tr = model(
                    prev_tokens,
                    aux,
                    past_audio=past_audio,
                    future_audio=future_audio,
                    future_rhythm=future_rhythm,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                    return_future=True,
                    target_steps=k_tgt,
                )
                loss = out_tr["logits"].float().square().mean() + sum(
                    fl.float().square().mean() for fl in out_tr["future_logits"]
                )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, f"missing grad for {name}")
                    assert param.grad is not None
                    self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_k4_ddcl_e2e_train_eval_freerun_and_7th_family_routing(self) -> None:
        """Verify k4_ddcl 1-epoch train, K4-TTA eval, constrained freerun, & routing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            final_idx, frax_idx = _write_two_corpus_dataset(root)
            ds_cfg = _make_ddcl_dataset_cfg(
                training_index_path=str(final_idx),
                data_root=str(final_idx.parent),
                extra_sources=((str(frax_idx), str(frax_idx.parent)),),
                context_len=8,
                ddcl_audio_steps=2,
                ddcl_target_steps=4,
                batch_size=2,
            )
            mc = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_DDCL,
                lstm_units=64,
                lstm_layers=1,
                lstm_dropout=0.0,
                fc_dims=(32, 32),
                fc_dropout=0.0,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=16,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=16,
                mtp_horizons=1,
                dropout_rate=0.0,
            )
            run_dir = root / "k4_ddcl_run"
            run_cfg = config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=2,
                rdrop_kl_weight=0.1,
                k4_rdrop=True,
                fuse_rdrop_batch=True,
                mixed_precision=False,
                use_ema=False,
                seed=7,
                model_output_dir=str(run_dir),
            )
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=run_cfg
            )
            summary = trainers.train_selection(exp, device="cpu")
            self.assertEqual(summary["epochs_completed"], 1)
            self.assertTrue(np.isfinite(float(summary["best_val_loss"])))

            loaded, _, _ = models.load_selection_checkpoint(
                run_dir / "best.pt", device="cpu"
            )
            assert isinstance(loaded, k4_ddcl_model.K4StreamDdclSelectionModel)
            val_charts = datasets.load_selection_split(ds_cfg, split="val")
            eval_dir = run_dir / "eval_out"
            rc = selection_eval.main(
                [
                    "--checkpoints",
                    str(run_dir / "best.pt"),
                    "--output_dir",
                    str(eval_dir),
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
            self.assertEqual(rc, 0)
            report = json.loads((eval_dir / "best.json").read_text("utf-8"))
            # 1-pass k4_ddcl loss equals 4-pass K4-TTA loss by exact equivariance.
            self.assertAlmostEqual(
                float(report["eval"]["micro"]["loss"]),
                float(report["k4_tta"]["micro"]["loss"]),
                places=4,
            )
            self.assertAlmostEqual(
                float(report["freerun_constrained"]["hard_validity"]), 1.0, places=5
            )

            # Verify eval_selection_ensemble recognizes k4_ddcl as 7th distinct family.
            scripts_dir = str(pathlib.Path(__file__).resolve().parents[2] / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            import eval_selection_ensemble  # noqa: PLC0415

            families = [
                constants.MODEL_TYPE_DDCL,
                constants.MODEL_TYPE_DDC,
                constants.MODEL_TYPE_ITGPT,
                constants.MODEL_TYPE_GLA,
                constants.MODEL_TYPE_K4_GLA,
                constants.MODEL_TYPE_K4_ITGPT,
                constants.MODEL_TYPE_K4_DDCL,
            ]
            rng = np.random.default_rng(13)
            per_chart = [
                [
                    rng.normal(size=(ch.n_steps, constants.N_ARROW_CLASSES)).astype(
                        np.float32
                    )
                    for _ in families
                ]
                for ch in val_charts
            ]
            ens_rep = eval_selection_ensemble.evaluate_oof_meta_router(
                val_charts,
                per_chart,
                [1.0 / len(families)] * len(families),
                n_folds=2,
                model_families=families,
                hierarchical_families=True,
            )
            self.assertEqual(sorted(families), ens_rep["family_names"])
            self.assertIn(constants.MODEL_TYPE_K4_DDCL, ens_rep["family_names"])
            self.assertEqual(len(ens_rep["family_names"]), 7)


if __name__ == "__main__":
    unittest.main()
