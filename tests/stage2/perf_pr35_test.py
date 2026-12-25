from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import pathlib
import tempfile
import unittest
from typing import Any, Literal
from unittest import mock

import numpy as np
import torch

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.stage2 import config, constants, datasets, evaluation, models, trainers
from stepcovnet.stage2 import eval as selection_eval
from stepcovnet.stage2.models.families import gla as gla_model


def _write_two_corpus_mert_dataset(
    root: pathlib.Path,
    *,
    n_steps: int = 12,
    mert_dim: int = 16,
) -> pathlib.Path:
    """Create a tiny two-corpus MERT dataset for PR #35 eval tests."""
    rows_pat = ("1000", "0100", "0010", "0001", "2000", "0100", "3000", "1001")

    def _make_split(
        corpus_root: pathlib.Path,
        bundle: str,
        specs: tuple[tuple[str, Literal["train", "val"]], ...],
        index_name: str,
    ) -> pathlib.Path:
        entries: list[training_index.TrainingIndexEntry] = []
        for idx_i, (song_id, split) in enumerate(specs):
            song_dir = corpus_root / bundle / song_id
            song_dir.mkdir(parents=True, exist_ok=True)
            (song_dir / f"{song_id}.ogg").write_bytes(b"")
            rows = [rows_pat[(i + idx_i) % len(rows_pat)] for i in range(n_steps)]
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
            rng = np.random.default_rng(350 + idx_i + len(song_id))
            np.save(
                song_dir / f"{song_id}.mert.npy",
                rng.normal(size=(700, mert_dim)).astype(np.float32),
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
        root / "final_data",
        "pack_a",
        (("tr_a", "train"), ("va_a", "val")),
        "training_index.json",
    )
    frax_idx = _make_split(
        root / "literature_fraxtil_orig",
        "fraxtil",
        (("tr_f", "train"), ("va_f", "val")),
        "training_index_standard.json",
    )
    return frax_idx if False else final_idx


def _make_base_dataset_cfg(
    root: pathlib.Path,
) -> config.SelectionDatasetConfig:
    final_idx = _write_two_corpus_mert_dataset(root)
    frax_dir = root / "literature_fraxtil_orig"
    frax_idx = frax_dir / "training_index_standard.json"
    return config.SelectionDatasetConfig(
        training_index_path=str(final_idx),
        data_root=str(final_idx.parent),
        extra_sources=((str(frax_idx), str(frax_dir)),),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=2,
        context_len=16,
        ddcl_audio_steps=4,
        ddcl_target_steps=4,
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
        motif_top_k=4,
        use_motif_v3_prev_cont=True,
        use_motif_v3_rhythm_context=True,
        use_future_rhythm_lookahead=True,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
        batch_size=2,
    )


def _build_model_cfg(model_type: str) -> config.SelectionModelConfig:
    if model_type == constants.MODEL_TYPE_K4_ITGPT:
        return config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            mert_dim=16,
            d_model=24,
            n_heads=4,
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
        )
    if model_type == constants.MODEL_TYPE_K4_GLA:
        return config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_GLA,
            mert_dim=16,
            d_model=24,
            n_heads=4,
            n_layers=2,
            gla_chunk_size=16,
            k4_gla_cross_every=2,
            use_mert_attack_sustain=True,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            use_k4_equivariant_head=True,
        )
    if model_type == constants.MODEL_TYPE_DDCL:
        return config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDCL,
            mert_dim=16,
            lstm_units=24,
            lstm_layers=2,
            lstm_dropout=0.0,
            fc_dims=(24, 16),
            fc_dropout=0.0,
            use_ddcl_future_rhythm=True,
            use_ddcl_target_aux_skip=True,
            ddcl_target_aux_skip_dim=16,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            use_k4_equivariant_head=True,
            mtp_horizons=2,
        )
    if model_type == constants.MODEL_TYPE_DDC:
        return config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            mert_dim=16,
            lstm_units=24,
            lstm_layers=2,
            lstm_dropout=0.0,
            fc_dropout=0.0,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            use_k4_equivariant_head=True,
            mtp_horizons=2,
        )
    raise AssertionError(f"Unsupported test model_type={model_type!r}")


def _assert_nested_close(
    tc: unittest.TestCase, actual: Any, expected: Any, *, atol: float = 1e-6
) -> None:
    if isinstance(expected, dict):
        tc.assertIsInstance(actual, dict)
        tc.assertEqual(set(actual.keys()), set(expected.keys()))
        for k in expected:
            _assert_nested_close(tc, actual[k], expected[k], atol=atol)
    elif isinstance(expected, list):
        tc.assertIsInstance(actual, list)
        tc.assertEqual(len(actual), len(expected))
        for a, e in zip(actual, expected, strict=True):
            _assert_nested_close(tc, a, e, atol=atol)
    elif isinstance(expected, float):
        tc.assertAlmostEqual(float(actual), expected, delta=atol)
    else:
        tc.assertEqual(actual, expected)


def _make_dispatch_spy(
    calls: list[tuple[str, bool]],
    orig_dispatch: Any,
) -> Any:
    """Create a wrapper capturing ``(audio_corruption, k4_tta)`` calls."""

    def _spy(*args: Any, **kwargs: Any) -> None:
        calls.append(
            (
                str(kwargs.get("audio_corruption", constants.GROUNDING_NONE)),
                bool(kwargs.get("k4_tta", False)),
            )
        )
        orig_dispatch(*args, **kwargs)

    return _spy


class PerfPr35Test(unittest.TestCase):
    """Verify PR #35 eval deduplication and compiled vs eager freerun routing."""

    def test_eval_exact_k4_skips_redundant_tta_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ds_cfg = _make_base_dataset_cfg(root)
            for model_type in (
                constants.MODEL_TYPE_K4_ITGPT,
                constants.MODEL_TYPE_K4_GLA,
            ):
                torch.manual_seed(35)
                exp = config.SelectionExperimentConfig(
                    dataset=ds_cfg,
                    model=_build_model_cfg(model_type),
                    run=config.SelectionRunConfig(seed=42, mixed_precision=False),
                )
                mdl = models.build_selection_model(exp)
                ckpt = root / f"{model_type}.pt"
                models.save_selection_checkpoint(mdl, exp, ckpt, extra={"epoch": 1})
                out_json = root / f"{model_type}.json"

                calls: list[tuple[str, bool]] = []
                orig_dispatch = evaluation._dispatch_charts_logits_batched

                with (
                    mock.patch.object(
                        evaluation,
                        "_dispatch_charts_logits_batched",
                        side_effect=_make_dispatch_spy(calls, orig_dispatch),
                        autospec=True,
                    ),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    rc = selection_eval.main(
                        [
                            "--checkpoint",
                            str(ckpt),
                            "--device",
                            "cpu",
                            "--diagnose_grounding",
                            "--k4_tta",
                            "--k4_tta_keep_step0",
                            "--corpus_breakdown",
                            "--output_json",
                            str(out_json),
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(
                    calls,
                    [
                        (constants.GROUNDING_NONE, False),
                        (constants.GROUNDING_SHUFFLE, False),
                        (constants.GROUNDING_ZEROS, False),
                    ],
                )
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(rep["k4_tta"], rep["eval"])
                for corpus_rep in rep["corpus_breakdown"].values():
                    self.assertEqual(corpus_rep["k4_tta"], corpus_rep["eval"])

    def test_eval_non_exact_k4_reuses_m0_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ds_cfg = _make_base_dataset_cfg(root)
            for model_type in (constants.MODEL_TYPE_DDCL, constants.MODEL_TYPE_DDC):
                torch.manual_seed(36)
                exp = config.SelectionExperimentConfig(
                    dataset=ds_cfg,
                    model=_build_model_cfg(model_type),
                    run=config.SelectionRunConfig(seed=42, mixed_precision=False),
                )
                mdl = models.build_selection_model(exp)
                ckpt = root / f"{model_type}.pt"
                models.save_selection_checkpoint(mdl, exp, ckpt, extra={"epoch": 1})
                out_json = root / f"{model_type}.json"

                # Capture standalone ground-truth reference passes before running PR #35 eval.
                charts = datasets.load_selection_split(exp.dataset, split="val")
                cpu_dev = torch.device("cpu")
                mdl.eval()
                ref_eval = evaluation.evaluate_selection_charts(
                    mdl, charts, exp, device=cpu_dev, seed=42, k4_tta=False
                )
                ref_k4 = evaluation.evaluate_selection_charts(
                    mdl,
                    charts,
                    exp,
                    device=cpu_dev,
                    seed=42,
                    k4_tta=True,
                    k4_tta_blend_mode="probs",
                    k4_tta_keep_step0=True,
                )
                ref_grounding = evaluation.diagnose_selection_grounding(
                    mdl, charts, exp, device=cpu_dev, seed=42
                )

                calls: list[tuple[str, bool]] = []
                orig_dispatch = evaluation._dispatch_charts_logits_batched

                with (
                    mock.patch.object(
                        evaluation,
                        "_dispatch_charts_logits_batched",
                        side_effect=_make_dispatch_spy(calls, orig_dispatch),
                        autospec=True,
                    ),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    rc = selection_eval.main(
                        [
                            "--checkpoint",
                            str(ckpt),
                            "--device",
                            "cpu",
                            "--diagnose_grounding",
                            "--k4_tta",
                            "--k4_tta_keep_step0",
                            "--corpus_breakdown",
                            "--output_json",
                            str(out_json),
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(
                    calls,
                    [
                        (constants.GROUNDING_NONE, True),
                        (constants.GROUNDING_SHUFFLE, False),
                        (constants.GROUNDING_ZEROS, False),
                    ],
                )
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                _assert_nested_close(self, rep["eval"], ref_eval, atol=1e-6)
                _assert_nested_close(self, rep["k4_tta"], ref_k4, atol=1e-6)
                _assert_nested_close(self, rep["grounding"], ref_grounding, atol=1e-6)
                self.assertIn("final_data", rep["corpus_breakdown"])
                self.assertIn("fraxtil", rep["corpus_breakdown"])
                for c_rep in rep["corpus_breakdown"].values():
                    self.assertIn("eval", c_rep)
                    self.assertIn("k4_tta", c_rep)
                    self.assertIn("grounding", c_rep)

    def test_eval_compile_passes_eager_model_to_freerun(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ds_cfg = _make_base_dataset_cfg(root)
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=_build_model_cfg(constants.MODEL_TYPE_K4_ITGPT),
                run=config.SelectionRunConfig(seed=42, mixed_precision=False),
            )
            eager_ckpt1 = models.build_selection_model(exp)
            torch.manual_seed(99)
            eager_ckpt2 = models.build_selection_model(exp)
            ckpt1 = root / "c1.pt"
            ckpt2 = root / "c2.pt"
            models.save_selection_checkpoint(
                eager_ckpt1, exp, ckpt1, extra={"epoch": 1}
            )
            models.save_selection_checkpoint(
                eager_ckpt2, exp, ckpt2, extra={"epoch": 2}
            )

            cpu_dev = torch.device("cpu")
            compiled_sentinel = torch.nn.Linear(4, 4)

            def _fake_load(
                path: str, **_kwargs: Any
            ) -> tuple[Any, Any, dict[str, Any]]:
                mdl = models.build_selection_model(exp)
                return mdl, exp, {"path": path}

            fake_tf = {
                "audio_corruption": "none",
                "micro": {
                    "n_charts": 2,
                    "n_steps": 24,
                    "loss": 1.0,
                    "ppl": 2.718,
                    "top1_acc": 0.5,
                    "top2_acc": 0.7,
                    "top3_acc": 0.8,
                    "top5_acc": 0.9,
                    "step_acc": 0.5,
                    "hold_acc": 0.5,
                    "hold_start_acc": 0.5,
                    "hold_end_acc": 0.5,
                    "single_acc": 0.5,
                    "jump_acc": 0.5,
                    "tf_hard_validity": 1.0,
                    "tf_violations": 0,
                },
                "macro": {
                    "loss": 1.0,
                    "ppl": 2.718,
                    "top1_acc": 0.5,
                    "top2_acc": 0.7,
                    "top3_acc": 0.8,
                    "step_acc": 0.5,
                    "hold_acc": 0.5,
                },
            }
            fake_fr = {
                "n_charts": 1.0,
                "n_steps": 100.0,
                "enforce_validity": 0.0,
                "hard_validity": 1.0,
                "n_violations": 0.0,
                "arrow_dist_match": 0.9,
                "note_kind_dist_match": 0.9,
                "pred_hold_start_rate": 0.05,
                "gt_hold_start_rate": 0.05,
                "pred_jump_rate": 0.1,
                "gt_jump_rate": 0.1,
                "pred_repeat_rate": 0.08,
                "gt_repeat_rate": 0.08,
                "pred_fast_jack_rate": 0.02,
                "gt_fast_jack_rate": 0.02,
                "pred_panel_entropy": 1.8,
                "gt_panel_entropy": 1.8,
            }

            with (
                mock.patch.object(
                    selection_eval.runtime,
                    "resolve_device",
                    return_value=cpu_dev,
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.models,
                    "load_selection_checkpoint",
                    side_effect=_fake_load,
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.datasets,
                    "load_selection_split",
                    return_value=[],
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval,
                    "_maybe_compile_eval_model",
                    return_value=compiled_sentinel,
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.evaluation,
                    "evaluate_selection_charts",
                    return_value=fake_tf,
                    autospec=True,
                ) as m_tf,
                mock.patch.object(
                    selection_eval.evaluation,
                    "evaluate_freerun_charts",
                    return_value=fake_fr,
                    autospec=True,
                ) as m_fr,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc1 = selection_eval.main(
                    [
                        "--checkpoint",
                        str(ckpt1),
                        "--device",
                        "cpu",
                        "--compile",
                        "--diagnose_freerun",
                    ]
                )
                rc2 = selection_eval.main(
                    [
                        "--checkpoints",
                        str(ckpt1),
                        str(ckpt2),
                        "--device",
                        "cpu",
                        "--compile",
                        "--diagnose_freerun",
                    ]
                )

            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            # Teacher-forced eval received the compiled wrapper; Free-Run received the eager module.
            self.assertGreaterEqual(len(m_tf.call_args_list), 3)
            for call in m_tf.call_args_list:
                self.assertIs(call.args[0], compiled_sentinel)
            self.assertEqual(len(m_fr.call_args_list), 6)
            for call in m_fr.call_args_list:
                self.assertIsNot(call.args[0], compiled_sentinel)
                self.assertIsInstance(call.args[0], torch.nn.Module)

    def test_train_keeps_eval_model_eager_when_compile_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ds_cfg = _make_base_dataset_cfg(root)
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=_build_model_cfg(constants.MODEL_TYPE_K4_GLA),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    compile_model=True,
                    compile_mode="reduce-overhead",
                    model_output_dir=str(root / "out"),
                ),
            )

            def _fake_compile(mod: torch.nn.Module, *_a: Any, **_kw: Any) -> Any:
                return mod

            with (
                mock.patch.object(
                    trainers.runtime,
                    "compile_for_device",
                    side_effect=_fake_compile,
                    autospec=True,
                ) as m_compile,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                trainers.train_selection(exp, device="cpu")
            # Only train_model is compiled (with compile_mode); eval_model stays eager.
            m_compile.assert_called_once()
            self.assertEqual(m_compile.call_args.kwargs.get("mode"), "reduce-overhead")
            self.assertNotIn("dynamic", m_compile.call_args.kwargs)

    def test_eval_maybe_compile_skips_gla_on_cuda_but_compiles_itgpt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_cfg = _make_base_dataset_cfg(pathlib.Path(tmp))
            gla_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=_build_model_cfg(constants.MODEL_TYPE_K4_GLA),
                run=config.SelectionRunConfig(),
            )
            hyb_cfg = dataclasses.replace(
                _build_model_cfg(constants.MODEL_TYPE_K4_GLA),
                model_type=constants.MODEL_TYPE_GLA,
                k4_gla_cross_every=0,
            )
            hyb_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=hyb_cfg,
                run=config.SelectionRunConfig(),
            )
            itgpt_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=_build_model_cfg(constants.MODEL_TYPE_K4_ITGPT),
                run=config.SelectionRunConfig(),
            )
            k4_gla_mdl = models.build_selection_model(gla_exp)
            hyb_mdl = models.build_selection_model(hyb_exp)
            itgpt_mdl = models.build_selection_model(itgpt_exp)
            self.assertIsInstance(k4_gla_mdl, gla_model.K4StreamGlaSelectionModel)
            self.assertIsInstance(hyb_mdl, gla_model.GlaHybridSelectionModel)
            cuda_dev = torch.device("cuda")
            compiled_sentinel = torch.nn.Linear(1, 1)

            with (
                mock.patch.object(
                    selection_eval.runtime,
                    "compile_for_device",
                    return_value=compiled_sentinel,
                    autospec=True,
                ) as m_compile,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                out_k4_gla = selection_eval._maybe_compile_eval_model(
                    k4_gla_mdl, cuda_dev, enable=True
                )
                out_hyb = selection_eval._maybe_compile_eval_model(
                    hyb_mdl, cuda_dev, enable=True
                )
                out_itgpt = selection_eval._maybe_compile_eval_model(
                    itgpt_mdl, cuda_dev, enable=True
                )
            self.assertIs(out_k4_gla, k4_gla_mdl)
            self.assertIs(out_hyb, hyb_mdl)
            self.assertIs(out_itgpt, compiled_sentinel)
            m_compile.assert_called_once_with(
                itgpt_mdl, cuda_dev, enable=True, dynamic=True
            )

    def test_audit_train_log_perf_flags_ep1_val_and_gpu_stalls(self) -> None:
        from tools.ci import audit_train_log_perf

        with tempfile.TemporaryDirectory() as tmp:
            log_path = pathlib.Path(tmp) / "train.log"
            log_path.write_text(
                "[ep 001/038] tr_ce=1.5 val_loss=1.45 (2172.1s data=0.1s gpu=348.1s val=1823.9s)\n"
                "[ep 002/038] tr_ce=1.2 val_loss=1.10 (71.1s data=0.1s gpu=69.3s val=1.7s)\n",
                encoding="utf-8",
            )
            rep = audit_train_log_perf.audit_train_log_perf(log_path)
            self.assertEqual(rep["status"], "WARN")
            self.assertTrue(
                any(r.startswith("ep1_val>180s(") for r in rep["reasons"]),
                rep["reasons"],
            )

    def test_batched_k4_tta_deduplicates_exact_k4_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_cfg = _make_base_dataset_cfg(pathlib.Path(tmp))
            charts = datasets.load_selection_split(ds_cfg, "val")
            cpu_dev = torch.device("cpu")
            itgpt_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=_build_model_cfg(constants.MODEL_TYPE_K4_ITGPT),
                run=config.SelectionRunConfig(seed=35),
            )
            k4_ddcl_cfg = dataclasses.replace(
                _build_model_cfg(constants.MODEL_TYPE_DDCL),
                model_type=constants.MODEL_TYPE_K4_DDCL,
                lstm_units=32,
                fc_dims=(32, 16),
                ddcl_attn_layers=1,
                ddcl_attn_heads=4,
            )
            ddcl_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=k4_ddcl_cfg,
                run=config.SelectionRunConfig(seed=35),
            )
            for exp in (itgpt_exp, ddcl_exp):
                mdl = models.build_selection_model(exp)
                mdl.eval()
                orig_forward = mdl.forward
                calls = 0

                def _counting_forward(
                    *args: Any,
                    _orig: Any = orig_forward,
                    **kwargs: Any,
                ) -> Any:
                    nonlocal calls
                    calls += 1
                    return _orig(*args, **kwargs)

                with mock.patch.object(
                    mdl, "forward", side_effect=_counting_forward, autospec=True
                ):
                    sgl_out, k4_out = (
                        evaluation.predict_charts_logits_single_and_k4_batched(
                            mdl,
                            charts,
                            exp,
                            device=cpu_dev,
                            eval_chart_batch_size=16,
                        )
                    )
                self.assertEqual(calls, 1, exp.model.model_type)
                for ch, s_lg, k_lg in zip(charts, sgl_out, k4_out, strict=True):
                    ref_s = evaluation.predict_chart_logits(
                        mdl, ch, exp, device=cpu_dev
                    )
                    ref_k4 = evaluation.predict_chart_logits_k4_tta(
                        mdl, ch, exp, device=cpu_dev
                    )
                    np.testing.assert_allclose(k_lg, ref_k4, atol=2e-5, rtol=1e-5)
                    np.testing.assert_allclose(s_lg, ref_s, atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
