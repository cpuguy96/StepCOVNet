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
from stepcovnet.stage2 import config, constants, evaluation, models, trainers
from stepcovnet.stage2 import eval as selection_eval
from stepcovnet.stage2.models.families import gla as gla_model
from stepcovnet.stage2.models.families import k4_ddcl_model, k4_itgpt_model


def _write_tiny_mert_dataset(
    root: pathlib.Path,
    *,
    n_steps: int = 12,
    mert_dim: int = 16,
) -> pathlib.Path:
    """Create a tiny self-contained synthetic MERT dataset for CPU tests."""
    song_specs: tuple[tuple[str, Literal["train", "val"]], ...] = (
        ("tr_song", "train"),
        ("va_song", "val"),
    )
    rows_pat = ("1000", "0100", "0010", "0001", "2000", "0100", "3000", "1001")
    entries: list[training_index.TrainingIndexEntry] = []
    for idx_i, (song_id, split) in enumerate(song_specs):
        song_dir = root / "pack" / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        (song_dir / f"{song_id}.ogg").write_bytes(b"")
        rows = [rows_pat[i % len(rows_pat)] for i in range(n_steps)]
        times = [0.25 * (i + 1) for i in range(n_steps)]
        codes = [int(r, 4) for r in rows]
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
        rng = np.random.default_rng(340 + idx_i)
        np.save(
            song_dir / f"{song_id}.mert.npy",
            rng.normal(size=(700, mert_dim)).astype(np.float32),
        )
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
    out_path = root / "training_index.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(dataclasses.asdict(idx), fh)
    return out_path


def _build_small_k4_itgpt_cfg(
    index_path: str = "unused.json",
    *,
    d_model: int = 16,
    n_heads: int = 2,
    out_dir: str = "",
    run_overrides: dict[str, object] | None = None,
) -> config.SelectionExperimentConfig:
    run_kw: dict[str, object] = {
        "epoch": 3,
        "steps_per_epoch": 1,
        "eval_every_epochs": 1,
        "mixed_precision": False,
        "resume": False,
        "model_output_dir": out_dir,
    }
    if run_overrides:
        run_kw.update(run_overrides)
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path=index_path,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=8,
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
            motif_top_k=2,
            use_motif_v3_prev_cont=True,
            use_motif_v3_rhythm_context=True,
            use_future_rhythm_lookahead=True,
            use_foot_stance_input=True,
            use_sustain_to_next_input=True,
            batch_size=1,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            mert_dim=16,
            d_model=d_model,
            n_heads=n_heads,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            use_mert_attack_sustain=True,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            use_k4_equivariant_head=True,
        ),
        run=config.SelectionRunConfig(**run_kw),  # type: ignore[arg-type]
    )


class PerfPr34Test(unittest.TestCase):
    """Verify PR #34 graph breaks, compile_mode, live perf warnings, and eval reuse."""

    def test_k4_gla_and_k4_itgpt_dynamo_zero_graph_breaks(self) -> None:
        if not hasattr(torch, "_dynamo"):
            self.skipTest("torch._dynamo unavailable")

        torch.manual_seed(34)
        b, seq_len, k_m = 1, 8, 2

        k4_gla_cfg = config.SelectionExperimentConfig(
            dataset=_build_small_k4_itgpt_cfg().dataset,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_GLA,
                mert_dim=16,
                d_model=16,
                n_heads=2,
                n_layers=1,
                gla_chunk_size=4,
                k4_gla_cross_every=1,
                use_mert_attack_sustain=True,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=8,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=8,
                use_k4_equivariant_head=True,
            ),
            run=config.SelectionRunConfig(),
        )
        k4_itgpt_cfg = _build_small_k4_itgpt_cfg(d_model=16, n_heads=2)

        for cls_expected, exp_cfg in (
            (gla_model.K4StreamGlaSelectionModel, k4_gla_cfg),
            (k4_itgpt_model.K4StreamItgptSelectionModel, k4_itgpt_cfg),
        ):
            mdl = models.build_selection_model(exp_cfg)
            self.assertIsInstance(mdl, cls_expected)
            mdl.eval()
            torch._dynamo.reset()
            explain = torch._dynamo.explain(mdl)(
                torch.randint(1, constants.VOCAB_SIZE, (b, seq_len)),
                torch.randn(b, seq_len, mdl.aux_dim),
                step_audio=torch.randn(b, seq_len, 2, 16),
                valid_mask=torch.ones((b, seq_len), dtype=torch.bool),
                motif_cand_feats=torch.randn(
                    b, seq_len, k_m, constants.MOTIF_V3_CAND_PLUS_DIM
                ),
                motif_cand_targets=torch.randint(
                    0, constants.VOCAB_SIZE, (b, seq_len, k_m, 4)
                ),
                motif_cand_valid=torch.ones((b, seq_len, k_m), dtype=torch.bool),
            )
            self.assertEqual(int(explain.graph_count), 1)
            self.assertEqual(len(explain.break_reasons), 0)

    def test_k4_ddcl_dynamo_only_expected_rnn_breaks(self) -> None:
        if not hasattr(torch, "_dynamo"):
            self.skipTest("torch._dynamo unavailable")

        torch.manual_seed(35)
        ds_cfg = dataclasses.replace(
            _build_small_k4_itgpt_cfg().dataset,
            ddcl_audio_steps=2,
            ddcl_target_steps=2,
        )
        k4_ddcl_cfg = config.SelectionExperimentConfig(
            dataset=ds_cfg,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_DDCL,
                mert_dim=16,
                lstm_units=16,
                lstm_layers=1,
                lstm_dropout=0.0,
                fc_dims=(16, 16),
                fc_dropout=0.0,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=8,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=8,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=8,
                use_k4_equivariant_head=True,
                mtp_horizons=2,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(k4_ddcl_cfg)
        self.assertIsInstance(mdl, k4_ddcl_model.K4StreamDdclSelectionModel)
        mdl.eval()
        b, ctx, k_tgt, aud_s, k_m = 1, 8, 2, 2, 2
        torch._dynamo.reset()
        explain = torch._dynamo.explain(mdl)(
            torch.randint(1, constants.VOCAB_SIZE, (b, ctx)),
            torch.randn(b, ctx, mdl.aux_dim),
            past_audio=torch.randn(b, k_tgt, aud_s, 2, 16),
            future_audio=torch.randn(b, k_tgt, aud_s, 2, 16),
            future_rhythm=torch.randn(
                b, k_tgt, aud_s, constants.DDCL_FUTURE_RHYTHM_DIM
            ),
            motif_cand_feats=torch.randn(
                b, k_tgt, k_m, constants.MOTIF_V3_CAND_PLUS_DIM
            ),
            motif_cand_targets=torch.randint(
                0, constants.VOCAB_SIZE, (b, k_tgt, k_m, 4)
            ),
            motif_cand_valid=torch.ones((b, k_tgt, k_m), dtype=torch.bool),
            return_future=True,
            target_steps=k_tgt,
        )
        self.assertGreaterEqual(int(explain.graph_count), 1)
        for br in explain.break_reasons:
            reason_txt = str(br.reason)
            self.assertTrue(
                ("LSTM" in reason_txt)
                or ("RNN" in reason_txt)
                or ("step_unsupported" in reason_txt),
                f"Unexpected K4-DDCL dynamo graph break: {reason_txt}",
            )

    def test_compile_mode_config_validation_and_forwarding(self) -> None:
        self.assertIsNone(config.SelectionRunConfig().compile_mode)
        self.assertIsNone(config.SelectionRunConfig(compile_mode="   ").compile_mode)
        rc_ro = config.SelectionRunConfig(compile_mode=" REDUCE-OVERHEAD ")
        self.assertEqual(rc_ro.compile_mode, "reduce-overhead")
        for valid_mode in (
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        ):
            parsed = config.SelectionRunConfig.from_dict({"compile_mode": valid_mode})
            self.assertEqual(parsed.compile_mode, valid_mode)
            self.assertEqual(parsed.as_dict()["compile_mode"], valid_mode)

        with self.assertRaises(ValueError):
            config.SelectionRunConfig(compile_mode="invalid-mode")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root)
            exp = _build_small_k4_itgpt_cfg(
                index_path=str(idx_path),
                out_dir=str(root / "out"),
                run_overrides={
                    "epoch": 1,
                    "compile_model": True,
                    "compile_mode": "reduce-overhead",
                },
            )
            with (
                mock.patch.object(
                    trainers.runtime,
                    "compile_for_device",
                    side_effect=lambda mod, *_a, **_kw: mod,
                    autospec=True,
                ) as m_compile,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                trainers.train_selection(exp, device="cpu")
            m_compile.assert_called_once()
            _, kw = m_compile.call_args
            self.assertEqual(kw["enable"], True)
            self.assertEqual(kw["mode"], "reduce-overhead")

    def test_train_perf_warning_val_gt_gpu_once_per_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root)
            exp = _build_small_k4_itgpt_cfg(
                index_path=str(idx_path),
                out_dir=str(root / "out"),
                run_overrides={
                    "epoch": 3,
                    "steps_per_epoch": 1,
                    "eval_every_epochs": 1,
                },
            )
            clock = [0.0]

            def _fake_perf_counter() -> float:
                clock[0] += 0.05
                return clock[0]

            real_eval = evaluation.evaluate_selection_charts

            def _slow_eval(*args: object, **kwargs: object) -> dict[str, object]:
                clock[0] += 5.0
                return real_eval(*args, **kwargs)  # type: ignore[arg-type]

            buf = io.StringIO()
            with (
                mock.patch.object(
                    trainers.time,
                    "perf_counter",
                    side_effect=_fake_perf_counter,
                    autospec=True,
                ),
                mock.patch.object(
                    evaluation,
                    "evaluate_selection_charts",
                    side_effect=_slow_eval,
                    autospec=True,
                ),
                contextlib.redirect_stdout(buf),
            ):
                trainers.train_selection(exp, device="cpu")

            out_text = buf.getvalue()
            val_warns = [
                ln
                for ln in out_text.splitlines()
                if "[PERF WARNING]" in ln and "> GPU train" in ln
            ]
            self.assertEqual(len(val_warns), 1, msg=out_text)
            self.assertIn("epoch 2:", val_warns[0])

    def test_eval_multi_checkpoint_reuses_compiled_model_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=6)
            exp_16 = _build_small_k4_itgpt_cfg(
                index_path=str(idx_path), d_model=16, n_heads=2
            )
            exp_24 = _build_small_k4_itgpt_cfg(
                index_path=str(idx_path), d_model=24, n_heads=2
            )

            ckpt1 = root / "ckpt1.pt"
            ckpt2 = root / "ckpt2.pt"
            ckpt3 = root / "ckpt3.pt"
            for seed_i, (exp_i, path_i) in enumerate(
                ((exp_16, ckpt1), (exp_16, ckpt2), (exp_24, ckpt3))
            ):
                torch.manual_seed(100 + seed_i)
                mdl_i = models.build_selection_model(exp_i)
                models.save_selection_checkpoint(
                    mdl_i, exp_i, path_i, extra={"epoch": seed_i + 1}
                )

            ref_1_json = root / "ref1.json"
            ref_2_json = root / "ref2.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc1 = selection_eval.main(
                    [
                        "--checkpoint",
                        str(ckpt1),
                        "--device",
                        "cpu",
                        "--output_json",
                        str(ref_1_json),
                    ]
                )
                rc2 = selection_eval.main(
                    [
                        "--checkpoint",
                        str(ckpt2),
                        "--device",
                        "cpu",
                        "--output_json",
                        str(ref_2_json),
                    ]
                )
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            ref1 = json.loads(ref_1_json.read_text(encoding="utf-8"))
            ref2 = json.loads(ref_2_json.read_text(encoding="utf-8"))

            compile_calls = 0

            class _CompiledProxy(torch.nn.Module):
                def __init__(self, inner: torch.nn.Module) -> None:
                    super().__init__()
                    self._orig_mod = inner

                def forward(self, *args: object, **kwargs: object) -> object:
                    return self._orig_mod(*args, **kwargs)

            def _counting_compile(
                model: torch.nn.Module,
                device: torch.device,
                *,
                enable: bool,
            ) -> torch.nn.Module:
                nonlocal compile_calls
                compile_calls += 1
                if enable:
                    return _CompiledProxy(model)
                return model

            multi_json = root / "multi.json"
            with (
                mock.patch.object(
                    selection_eval,
                    "_maybe_compile_eval_model",
                    side_effect=_counting_compile,
                    autospec=True,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc_multi = selection_eval.main(
                    [
                        "--checkpoints",
                        str(ckpt1),
                        str(ckpt2),
                        str(ckpt3),
                        "--device",
                        "cpu",
                        "--compile",
                        "--output_json",
                        str(multi_json),
                    ]
                )
            self.assertEqual(rc_multi, 0)
            # ckpt1 and ckpt2 share exp_fp (compiled once), ckpt3 has a different d_model.
            self.assertEqual(compile_calls, 2)

            multi = json.loads(multi_json.read_text(encoding="utf-8"))["reports"]
            self.assertAlmostEqual(
                multi[str(ckpt1)]["eval"]["micro"]["loss"],
                ref1["eval"]["micro"]["loss"],
                places=6,
            )
            self.assertAlmostEqual(
                multi[str(ckpt1)]["eval"]["micro"]["top1_acc"],
                ref1["eval"]["micro"]["top1_acc"],
                places=6,
            )
            self.assertAlmostEqual(
                multi[str(ckpt2)]["eval"]["micro"]["loss"],
                ref2["eval"]["micro"]["loss"],
                places=6,
            )
            self.assertAlmostEqual(
                multi[str(ckpt2)]["eval"]["micro"]["top1_acc"],
                ref2["eval"]["micro"]["top1_acc"],
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
