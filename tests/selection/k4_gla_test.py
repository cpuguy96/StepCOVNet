"""Unit & integration tests for PR #19: k4_gla regular-representation family."""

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
    models,
    trainers,
)
from stepcovnet.selection import (
    eval as selection_eval,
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


class K4StreamGlaTest(unittest.TestCase):
    """Verify k4_gla permutation tables, causality, K4 equivariance, AMP, & e2e."""

    def test_k4_perm_tables_match_k4_batch_mirror_bit_exact(self) -> None:
        """Verify aux_k4_perm & cand_k4_perm match _K4BatchMirror with atol=0."""
        torch.manual_seed(17)
        ds_cfg = _make_full_feature_dataset_cfg()
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))

        aux_perm = gla_model.build_aux_k4_perm_table(
            ds_cfg.aux_dim,
            hold_state_slice=ds_cfg.hold_state_slice,
            panel_recency_slice=ds_cfg.panel_recency_slice,
            motif_slice=ds_cfg.motif_slice,
            foot_stance_slice=ds_cfg.foot_stance_slice,
        )
        aux = torch.randn(2, 12, ds_cfg.aux_dim)
        torch.testing.assert_close(aux[..., aux_perm[0]], aux, atol=0.0, rtol=0.0)
        for m in (1, 2, 3):
            expected_aux = mirror.mirror_aux(aux, m)
            torch.testing.assert_close(
                aux[..., aux_perm[m]], expected_aux, atol=0.0, rtol=0.0
            )
            # Check Klein-4 group closure: stream s on m-mirrored == stream s ^ m.
            for s in constants.MIRROR_MODES:
                torch.testing.assert_close(
                    expected_aux[..., aux_perm[s]],
                    aux[..., aux_perm[s ^ m]],
                    atol=0.0,
                    rtol=0.0,
                )

        for cand_dim in (
            constants.MOTIF_V3_CAND_DIM,
            constants.MOTIF_V3_CAND_PLUS_DIM,
        ):
            cand_perm = gla_model.build_cand_k4_perm_table(cand_dim)
            cf = torch.randn(2, 10, 6, cand_dim)
            ct = torch.randint(0, constants.N_ARROW_CLASSES, (2, 10, 6, 4))
            torch.testing.assert_close(cf[..., cand_perm[0]], cf, atol=0.0, rtol=0.0)
            for m in (1, 2, 3):
                mirrored = mirror.mirror_motif_cands(
                    {"motif_cand_feats": cf, "motif_cand_targets": ct}, m
                )
                torch.testing.assert_close(
                    cf[..., cand_perm[m]],
                    mirrored["motif_cand_feats"],
                    atol=0.0,
                    rtol=0.0,
                )

    def test_k4_gla_d_audio_cap_causality_and_exact_equivariance(self) -> None:
        """Verify d_audio=min(256,d_model), causality <= 1e-6, & K4 equiv < 2e-5."""
        ds_cfg = _make_full_feature_dataset_cfg(context_len=16)
        mc_320 = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_GLA,
            d_model=320,
            n_heads=8,
            n_layers=2,
            n_audio_layers=1,
            gla_chunk_size=8,
            gla_local_window=8,
            gla_local_every=2,
            mert_dim=16,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=64,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
            prophetnet_horizons=1,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
        )
        m320 = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_320, run=config.SelectionRunConfig()
            )
        )
        assert isinstance(m320, gla_model.K4StreamGlaSelectionModel)
        self.assertEqual(m320.stream_dim, 80)
        self.assertEqual(m320.stream_heads, 4)
        self.assertEqual(m320.d_audio, 256)
        self.assertEqual(m320.audio_heads, 8)
        self.assertTrue(models.is_attention_seq_model(m320))

        torch.manual_seed(29)
        mc = dataclasses.replace(
            mc_320,
            d_model=64,
            n_heads=4,
            n_layers=3,
            gla_local_every=3,
            prophetnet_horizons=2,
            dropout_rate=0.0,
            audio_dropout=0.0,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, gla_model.K4StreamGlaSelectionModel)
        self.assertEqual(model.stream_dim, 16)
        self.assertEqual(model.d_audio, 64)

        b, seq_len, k_cap = 2, 16, 4
        win_len = 2 * ds_cfg.audio_radius + 1
        cand_dim = (
            constants.MOTIF_V3_CAND_PLUS_DIM
            if ds_cfg.use_motif_v3_rhythm_context
            else constants.MOTIF_V3_CAND_DIM
        )
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        step_audio = torch.randn(b, seq_len, win_len, 16)
        cf = torch.randn(b, seq_len, k_cap, cand_dim)
        cf[..., 0] = 1.0
        # Build mutually consistent K4 cand_targets[b, t, j, k] = MIRROR_TABLES[k, base_c].
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap))
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)  # (4, 256)
        ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()  # (B, L, K, 4)
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)
        vm = torch.ones((b, seq_len), dtype=torch.bool)
        vm[1, 13:] = False

        with torch.no_grad():
            out0 = model(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=vm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )

        # 1) Strict causality <= 1e-6: mutate tokens, causal aux, & cands at t >= 8.
        k_split = 8
        prev_mut = prev_tokens.clone()
        prev_mut[:, k_split:] = torch.randint(
            0, constants.N_ARROW_CLASSES, (b, seq_len - k_split)
        )
        step_aux_mut = aux.clone()
        non_audio_cols = [
            i for i in range(ds_cfg.aux_dim) if i not in ds_cfg.audio_aux_indices
        ]
        step_aux_mut[:, k_split:, non_audio_cols] = torch.randn(
            b, seq_len - k_split, len(non_audio_cols)
        )
        cf_mut = cf.clone()
        cf_mut[:, k_split:] = torch.randn(b, seq_len - k_split, k_cap, cand_dim)
        cf_mut[:, k_split:, :, 0] = 1.0
        ct_mut = ct.clone()
        ct_mut[:, k_split:] = ct[:, k_split:].flip(dims=(2,))
        cv_mut = cv.clone()
        cv_mut[:, k_split:, 2:] = False

        with torch.no_grad():
            out_mut = model(
                prev_mut,
                aux,
                step_aux=step_aux_mut,
                step_audio=step_audio,
                valid_mask=vm,
                motif_cand_feats=cf_mut,
                motif_cand_targets=ct_mut,
                motif_cand_valid=cv_mut,
            )
        causal_err = float(
            (out_mut["logits"][:, :k_split] - out0["logits"][:, :k_split])
            .abs()
            .max()
            .item()
        )
        self.assertLessEqual(causal_err, 1e-6)

        # 2) Exact K4 equivariance < 2e-5 across all m in {0, 1, 2, 3}.
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))
        tta_accum = out0["logits"].clone() * 0.0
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
                out_m = model(
                    p_m,
                    a_m,
                    step_audio=step_audio,
                    valid_mask=vm,
                    motif_cand_feats=cf_m,
                    motif_cand_targets=ct_m,
                    motif_cand_valid=cv,
                )
            unmirrored_logits = out_m["logits"][..., cls_perm]
            err = float((unmirrored_logits - out0["logits"]).abs().max().item())
            self.assertLess(err, 2e-5, f"K4 equivariance failed for m={m}: err={err}")
            fut_err = float(
                (out_m["future_logits"][0][..., cls_perm] - out0["future_logits"][0])
                .abs()
                .max()
                .item()
            )
            self.assertLess(
                fut_err, 2e-5, f"K4 future head equivariance failed for m={m}"
            )
            tta_accum = tta_accum + unmirrored_logits * 0.25

        # 1-pass vs 4-pass K4-TTA parity.
        tta_diff = float((tta_accum - out0["logits"]).abs().max().item())
        self.assertLess(tta_diff, 2e-5)

        # Config validation rejects bad d_model for k4_gla.
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_GLA, d_model=66
            )

    def test_k4_gla_amp_fp16_and_bf16_finite_forward_backward(self) -> None:
        """Verify fp16 & bf16 autocast forward/backward produce finite grads on CPU."""
        ds_cfg = _make_full_feature_dataset_cfg(context_len=16)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_GLA,
            d_model=64,
            n_heads=4,
            n_layers=3,
            n_audio_layers=1,
            gla_chunk_size=8,
            gla_local_window=8,
            gla_local_every=3,
            mert_dim=16,
            use_rvq=False,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=32,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
        )
        for amp_dtype in (torch.bfloat16, torch.float16):
            torch.manual_seed(37)
            model = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
                )
            ).train()
            prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (2, 12))
            prev_tokens[:, 0] = constants.START_TOKEN_ID
            aux = torch.randn(2, 12, ds_cfg.aux_dim)
            step_audio = torch.randn(2, 12, 2 * ds_cfg.audio_radius + 1, 16)
            mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
            base_c = torch.randint(0, constants.N_ARROW_CLASSES, (2, 12, 3))
            cf = torch.randn(2, 12, 3, constants.MOTIF_V3_CAND_PLUS_DIM)
            cf[..., 0] = 1.0
            ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
            cv = torch.ones((2, 12, 3), dtype=torch.bool)
            targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 12))

            with torch.autocast(device_type="cpu", dtype=amp_dtype):
                out = model(
                    prev_tokens,
                    aux,
                    step_audio=step_audio,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                )
            logits = out["logits"]
            self.assertEqual(logits.dtype, torch.float32)
            self.assertTrue(torch.isfinite(logits).all())
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, constants.N_ARROW_CLASSES), targets.reshape(-1)
            )
            loss.backward()
            grad_norms = [
                p.grad.abs().max().item()
                for p in model.parameters()
                if p.grad is not None
            ]
            self.assertGreater(len(grad_norms), 0)
            self.assertTrue(all(np.isfinite(g) for g in grad_norms))

    def test_k4_gla_e2e_train_eval_freerun_and_wave7_config(self) -> None:
        """Verify k4_gla trains, evaluates (bs=1 vs bs=4 & K4-TTA), freerun, & Wave-7 JSON."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_path = (
            repo_root
            / "configs/selection/k4_gla_mert_allpad_320d_9l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv4_s42_bs24_cos40.json"
        )
        wave7_exp = config.SelectionExperimentConfig.from_json(cfg_path)
        self.assertEqual(wave7_exp.model.model_type, constants.MODEL_TYPE_K4_GLA)
        self.assertEqual(wave7_exp.model.d_model, 320)
        self.assertEqual(wave7_exp.model.n_layers, 9)
        self.assertEqual(wave7_exp.model.prophetnet_horizons, 1)
        self.assertEqual(wave7_exp.dataset.mirror_modes, (0,))
        self.assertFalse(wave7_exp.run.k4_rdrop)
        self.assertAlmostEqual(wave7_exp.run.rdrop_kl_weight, 0.5)
        wave7_model = models.build_selection_model(wave7_exp)
        assert isinstance(wave7_model, gla_model.K4StreamGlaSelectionModel)
        self.assertEqual(wave7_model.stream_dim, 80)
        self.assertEqual(wave7_model.d_audio, 256)
        self.assertEqual(wave7_model.stream_heads, 4)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            final_idx, frax_idx = _write_two_corpus_dataset(
                root, n_steps_short=12, n_steps_long=20
            )
            run_dir = root / "k4_gla_run"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(final_idx),
                    data_root=str(root / "final_data"),
                    extra_sources=(
                        (str(frax_idx), str(root / "literature_fraxtil_orig")),
                    ),
                    audio_feature_type=constants.AUDIO_TYPE_MERT,
                    audio_radius=2,
                    context_len=16,
                    mirror_augment=True,
                    mirror_modes=(0,),
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_density_input=True,
                    use_difficulty_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=3,
                    motif_min_lag_beats=4.0,
                    motif_min_sim=0.5,
                    motif_top_k=4,
                    use_motif_v3_prev_cont=True,
                    use_motif_v3_rhythm_context=True,
                    use_future_rhythm_lookahead=True,
                    use_foot_stance_input=True,
                    use_sustain_to_next_input=True,
                    batch_size=4,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_K4_GLA,
                    d_model=64,
                    n_heads=4,
                    n_layers=3,
                    n_audio_layers=1,
                    gla_chunk_size=8,
                    gla_local_window=8,
                    gla_local_every=3,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    use_rvq=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    use_itgpt_aux_head_skip=True,
                    itgpt_aux_head_skip_dim=32,
                    use_mert_attack_sustain=True,
                    use_abs_pos=False,
                    prophetnet_horizons=1,
                    mert_dim=16,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=16,
                    use_biaudio_encoder=True,
                    biaudio_layers=1,
                    use_causal_song_memory=True,
                    causal_song_memory_dim=16,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    rdrop_kl_weight=0.5,
                    k4_rdrop=False,
                    fuse_rdrop_batch=True,
                    panel_aux_loss_weight=0.15,
                    note_kind_aux_loss_weight=0.2,
                    mixed_precision=False,
                    eval_precision="fp32",
                    seed=42,
                    model_output_dir=str(run_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((run_dir / "best.pt").is_file())

            reloaded, _, _ = models.load_selection_checkpoint(
                run_dir / "best.pt", device="cpu"
            )
            val_charts = datasets.load_selection_split(exp.dataset, split="val")
            rep_bs1 = evaluation.evaluate_selection_charts(
                reloaded,
                val_charts,
                exp,
                device=torch.device("cpu"),
                eval_chart_batch_size=1,
            )
            rep_bs4 = evaluation.evaluate_selection_charts(
                reloaded,
                val_charts,
                exp,
                device=torch.device("cpu"),
                eval_chart_batch_size=4,
            )
            self.assertAlmostEqual(
                float(rep_bs1["micro"]["loss"]),
                float(rep_bs4["micro"]["loss"]),
                places=5,
            )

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
            self.assertIn("eval", report)
            self.assertIn("k4_tta", report)
            self.assertIn("corpus_breakdown", report)
            self.assertIn("final_data", report["corpus_breakdown"])
            self.assertIn("fraxtil", report["corpus_breakdown"])
            # 1-pass k4_gla loss equals 4-pass K4-TTA loss by exact equivariance.
            self.assertAlmostEqual(
                float(report["eval"]["micro"]["loss"]),
                float(report["k4_tta"]["micro"]["loss"]),
                places=4,
            )
            self.assertAlmostEqual(
                float(report["freerun_constrained"]["hard_validity"]), 1.0, places=5
            )

    def test_wave8_k4_gla_and_tpu_i10_configs_validate_and_build(self) -> None:
        """Verify Wave-8 K4-GLA 320d s123, 384d/11L s42, & TPU I10-Full configs."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_dir = repo_root / "configs" / "selection"
        specs = (
            (
                "k4_gla_mert_allpad_320d_9l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv5_s123_bs24_cos40.json",
                constants.MODEL_TYPE_K4_GLA,
                320,
                123,
                True,
            ),
            (
                "k4_gla_mert_allpad_384d_11l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv5_s42_bs24_cos40.json",
                constants.MODEL_TYPE_K4_GLA,
                384,
                42,
                True,
            ),
            (
                "itgpt_mert_allpad_large_ctx256_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv5_s123_bs24_s180_cos32.json",
                constants.MODEL_TYPE_ITGPT,
                384,
                123,
                False,
            ),
        )
        for fname, mtype, d_mod, exp_seed, exp_compile in specs:
            p = cfg_dir / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            exp = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(exp.model.model_type, mtype)
            self.assertEqual(exp.model.d_model, d_mod)
            self.assertEqual(exp.run.seed, exp_seed)
            self.assertEqual(exp.run.compile_model, exp_compile)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertEqual(
                exp.run.kd_teacher_logits_path,
                "data/allpad_kd_teacher_v5/allpad_w6_k4_top64.npz",
            )
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, p.stem)
            mdl = models.build_selection_model(exp)
            if mtype == constants.MODEL_TYPE_K4_GLA:
                assert isinstance(mdl, gla_model.K4StreamGlaSelectionModel)
                self.assertEqual(mdl.stream_dim, d_mod // 4)
                self.assertEqual(mdl.d_audio, 256)
                self.assertEqual(mdl.stream_heads, 4)
                self.assertEqual(exp.dataset.mirror_modes, (0,))
                self.assertFalse(exp.run.k4_rdrop)
            else:
                self.assertIsInstance(mdl, models.ItgptSelectionModel)
                self.assertEqual(exp.dataset.batch_size, 24)
                self.assertEqual(exp.run.steps_per_epoch, 180)
                self.assertEqual(exp.run.tpu_sync_every_steps, 6)
                self.assertTrue(exp.run.tpu_compile_step_tail)
                self.assertEqual(exp.run.eval_every_epochs, 2)
                self.assertAlmostEqual(exp.run.learning_rate, 0.0004)

    def test_pr31_k4_gla_cross_every_chunk32_causality_and_equivariance(self) -> None:
        """Verify PR #31: default cross_every=0 parity, cross_every=3, & chunk_size=32."""
        ds_cfg = _make_full_feature_dataset_cfg(context_len=38)
        mc_default = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_GLA,
            d_model=64,
            n_heads=4,
            n_layers=6,
            n_audio_layers=1,
            gla_chunk_size=32,
            gla_local_window=8,
            gla_local_every=3,
            mert_dim=16,
            dropout_rate=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=32,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
            prophetnet_horizons=1,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
        )
        self.assertEqual(mc_default.k4_gla_cross_every, 0)
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_GLA,
                d_model=64,
                k4_gla_cross_every=-1,
            )

        # 1) k4_gla_cross_every=0 preserves exact state_dict keys & forward logits.
        torch.manual_seed(31)
        m_ref = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_default, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(m_ref, gla_model.K4StreamGlaSelectionModel)
        self.assertEqual(len(m_ref.cross_layers), 0)
        self.assertIsNone(m_ref.cross_audio_proj)
        self.assertNotIn(
            "cross_audio_proj.weight",
            m_ref.state_dict(),
        )

        # ChunkedGatedLinearAttention chunk_size=32 parity vs forward_recurrent.
        gla_blk = m_ref.layers[0].mixer
        assert isinstance(gla_blk, gla_model.ChunkedGatedLinearAttention)
        self.assertEqual(gla_blk.chunk_size, 32)
        self.assertEqual(tuple(gla_blk._tril_mask.shape), (1, 1, 1, 32, 32))
        x_gla = torch.randn(2, 38, m_ref.stream_dim)
        vm_gla = torch.ones((2, 38), dtype=torch.bool)
        vm_gla[1, 33:] = False
        with torch.no_grad():
            y_chunk = gla_blk(x_gla, valid_mask=vm_gla)
            y_rec = gla_blk.forward_recurrent(x_gla, valid_mask=vm_gla)
        self.assertLess(float((y_chunk - y_rec).abs().max().item()), 1e-4)

        b, seq_len, k_cap = 2, 38, 4
        cand_dim = constants.MOTIF_V3_CAND_PLUS_DIM
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        step_audio = torch.randn(b, seq_len, 2, 16)
        cf = torch.randn(b, seq_len, k_cap, cand_dim)
        cf[..., 0] = 1.0
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap))
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
        ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)
        vm = torch.ones((b, seq_len), dtype=torch.bool)
        vm[1, 33:] = False

        # Reload identical state_dict into an explicit k4_gla_cross_every=0 build.
        mc_zero = dataclasses.replace(mc_default, k4_gla_cross_every=0)
        m_zero = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_zero, run=config.SelectionRunConfig()
            )
        ).eval()
        m_zero.load_state_dict(m_ref.state_dict(), strict=True)
        with torch.no_grad():
            out_ref = m_ref(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=vm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )["logits"]
            out_zero = m_zero(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=vm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )["logits"]
        self.assertEqual(float((out_ref - out_zero).abs().max().item()), 0.0)

        # 2) k4_gla_cross_every=3: 6 layers -> 2 interleaved shared-audio cross layers.
        torch.manual_seed(32)
        mc_cross = dataclasses.replace(mc_default, k4_gla_cross_every=3)
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_cross, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, gla_model.K4StreamGlaSelectionModel)
        self.assertEqual(len(model.cross_layers), 2)
        self.assertEqual(model._layer_to_cross_idx, {2: 0, 5: 1})
        self.assertIsNotNone(model.cross_audio_proj)

        with torch.no_grad():
            out0 = model(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=vm,
                audio_valid_mask=vm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )

        # Strict causality <= 1e-6: perturb t >= k_split.
        k_split = 19
        prev_mut = prev_tokens.clone()
        prev_mut[:, k_split:] = torch.randint(
            0, constants.N_ARROW_CLASSES, (b, seq_len - k_split)
        )
        step_aux_mut = aux.clone()
        non_audio_cols = [
            i for i in range(ds_cfg.aux_dim) if i not in ds_cfg.audio_aux_indices
        ]
        step_aux_mut[:, k_split:, non_audio_cols] = torch.randn(
            b, seq_len - k_split, len(non_audio_cols)
        )
        cf_mut = cf.clone()
        cf_mut[:, k_split:] = torch.randn(b, seq_len - k_split, k_cap, cand_dim)
        cf_mut[:, k_split:, :, 0] = 1.0
        ct_mut = ct.clone()
        ct_mut[:, k_split:] = ct[:, k_split:].flip(dims=(2,))
        cv_mut = cv.clone()
        cv_mut[:, k_split:, 2:] = False

        with torch.no_grad():
            out_mut = model(
                prev_mut,
                aux,
                step_aux=step_aux_mut,
                step_audio=step_audio,
                valid_mask=vm,
                audio_valid_mask=vm,
                motif_cand_feats=cf_mut,
                motif_cand_targets=ct_mut,
                motif_cand_valid=cv_mut,
            )
        causal_err = float(
            (out_mut["logits"][:, :k_split] - out0["logits"][:, :k_split])
            .abs()
            .max()
            .item()
        )
        self.assertLessEqual(causal_err, 1e-6)

        # Exact K4 equivariance < 2e-5 across m in (0, 1, 2, 3) & 1-pass == 4-pass TTA.
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))
        tta_accum = out0["logits"].clone() * 0.0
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
                out_m = model(
                    p_m,
                    a_m,
                    step_audio=step_audio,
                    valid_mask=vm,
                    audio_valid_mask=vm,
                    motif_cand_feats=cf_m,
                    motif_cand_targets=ct_m,
                    motif_cand_valid=cv,
                )
            unmirrored = out_m["logits"][..., cls_perm]
            err = float((unmirrored - out0["logits"]).abs().max().item())
            self.assertLess(err, 2e-5, f"K4 equivariance failed for m={m}: err={err}")
            tta_accum = tta_accum + unmirrored * 0.25
        self.assertLess(float((tta_accum - out0["logits"]).abs().max().item()), 2e-5)

        # Incremental pre-encoded audio_ctx + audio_valid_mask parity (T_aud > L_cur).
        with torch.no_grad():
            pre_aud, _ = model.encode_audio_context(step_audio, aux, valid_mask=vm)
            pre_bi = model.encode_biaudio_context(aux, audio_ctx=pre_aud, valid_mask=vm)
            inc_out = model(
                prev_tokens[:, :14],
                aux[:, :14],
                audio_ctx=pre_aud,
                biaudio_ctx=pre_bi,
                audio_valid_mask=vm,
                motif_cand_feats=cf[:, :14],
                motif_cand_targets=ct[:, :14],
                motif_cand_valid=cv[:, :14],
            )["logits"]
        self.assertLess(
            float((inc_out - out0["logits"][:, :14]).abs().max().item()), 1e-6
        )

        # Finite bf16 & fp32 fwd+bwd across all parameters (incl. chunk=32 & cross_layers).
        model.train()
        for dtype in (torch.float32, torch.bfloat16):
            model.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cpu", dtype=dtype, enabled=(dtype == torch.bfloat16)
            ):
                out_tr = model(
                    prev_tokens,
                    aux,
                    step_audio=step_audio,
                    valid_mask=vm,
                    audio_valid_mask=vm,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                )
                loss = out_tr["logits"].float().square().mean()
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, f"missing grad for {name}")
                    assert param.grad is not None
                    self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_k4_gla_rdrop_dedup_cross_and_unmasked_grad_parity(self) -> None:
        """Verify K4StreamGlaSelectionModel rdrop_dedup_audio & valid_mask=None parity."""
        torch.manual_seed(97)
        ds_cfg = _make_full_feature_dataset_cfg(context_len=16)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_GLA,
            d_model=64,
            n_heads=4,
            n_audio_layers=1,
            n_layers=6,
            gla_chunk_size=8,
            gla_local_window=8,
            gla_local_every=3,
            k4_gla_cross_every=3,
            mert_dim=16,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=32,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
            prophetnet_horizons=1,
            dropout_rate=0.0,
            audio_dropout=0.0,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            use_k4_equivariant_head=True,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, gla_model.K4StreamGlaSelectionModel)

        b, seq_len, k_cap = 4, 16, 4
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux_half = torch.randn(b // 2, seq_len, ds_cfg.aux_dim)
        aux = torch.cat((aux_half, aux_half), dim=0)
        aud_half = torch.randn(b // 2, seq_len, 2 * ds_cfg.audio_radius + 1, 16)
        step_audio = torch.cat((aud_half, aud_half), dim=0)
        vm_ones = torch.ones((b, seq_len), dtype=torch.bool)
        cf = torch.randn(b, seq_len, k_cap, constants.MOTIF_V3_CAND_PLUS_DIM)
        ct = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap, 4))
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)

        model.zero_grad(set_to_none=True)
        out_full = model(
            prev_tokens,
            aux,
            step_audio=step_audio,
            valid_mask=vm_ones,
            motif_cand_feats=cf,
            motif_cand_targets=ct,
            motif_cand_valid=cv,
            rdrop_dedup_audio=False,
        )
        out_full["logits"].square().mean().backward()
        grads_full = {
            n: p.grad.detach().clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }

        model.zero_grad(set_to_none=True)
        out_fast = model(
            prev_tokens,
            aux,
            step_audio=step_audio,
            valid_mask=None,
            motif_cand_feats=cf,
            motif_cand_targets=ct,
            motif_cand_valid=cv,
            rdrop_dedup_audio=True,
        )
        out_fast["logits"].square().mean().backward()

        self.assertLess(
            float((out_fast["logits"] - out_full["logits"]).abs().max().item()), 1e-5
        )
        for name, param in model.named_parameters():
            if name in grads_full and param.grad is not None:
                diff = float((param.grad - grads_full[name]).abs().max().item())
                self.assertLess(diff, 1e-5, f"grad mismatch for {name}: {diff}")
