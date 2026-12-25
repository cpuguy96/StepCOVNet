from __future__ import annotations

import contextlib
import io
import json
import logging
import pathlib
import tempfile
import unittest
from unittest import mock

import torch

from stepcovnet.stage2 import config, constants, models
from stepcovnet.stage2 import eval as selection_eval
from stepcovnet.stage2.models.families import gla as gla_model
from tools.ci import audit_train_log_perf


def _build_small_ddcl_cfg() -> config.SelectionExperimentConfig:
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=8,
            ddcl_audio_steps=2,
            ddcl_target_steps=2,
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
            model_type=constants.MODEL_TYPE_DDCL,
            mert_dim=16,
            lstm_units=8,
            lstm_layers=1,
            lstm_dropout=0.0,
            fc_dims=(8, 8),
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


def _build_small_k4_gla_cfg() -> config.SelectionExperimentConfig:
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=8,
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


class PerfPr32Test(unittest.TestCase):
    """Verify PR #32 eval --compile, train.log perf audit, and dynamo explain."""

    def test_eval_compile_flag_and_fallback(self) -> None:
        parser = selection_eval._build_parser()
        default_args = parser.parse_args(["--checkpoint", "a.pt"])
        self.assertFalse(default_args.compile)
        compile_args = parser.parse_args(["--checkpoint", "a.pt", "--compile"])
        self.assertTrue(compile_args.compile)

        tiny = torch.nn.Linear(4, 4)
        self.assertIs(
            selection_eval._maybe_compile_eval_model(
                tiny, torch.device("cpu"), enable=True
            ),
            tiny,
        )
        self.assertIs(
            selection_eval._maybe_compile_eval_model(
                tiny, torch.device("cuda"), enable=False
            ),
            tiny,
        )

        sentinel = torch.nn.Linear(4, 4)
        cuda_dev = torch.device("cuda")
        with mock.patch.object(
            selection_eval.runtime,
            "compile_for_device",
            return_value=sentinel,
            autospec=True,
        ) as m_cmp:
            out_mod = selection_eval._maybe_compile_eval_model(
                tiny, cuda_dev, enable=True
            )
            self.assertIs(out_mod, sentinel)
            m_cmp.assert_called_once_with(tiny, cuda_dev, enable=True, dynamic=True)

        buf = io.StringIO()
        with (
            mock.patch.object(
                selection_eval.runtime,
                "compile_for_device",
                side_effect=RuntimeError("mock compile error"),
                autospec=True,
            ),
            contextlib.redirect_stdout(buf),
        ):
            fallback_mod = selection_eval._maybe_compile_eval_model(
                tiny, cuda_dev, enable=True
            )
        self.assertIs(fallback_mod, tiny)
        self.assertIn("falling back to eager", buf.getvalue())

        # End-to-end eval.main --compile wiring with mocked checkpoint/split/eval.
        dummy_exp = _build_small_ddcl_cfg()
        fake_report = {
            "checkpoint": "a.pt",
            "model_type": constants.MODEL_TYPE_DDCL,
            "audio_feature_type": constants.AUDIO_TYPE_MERT,
            "split": "val",
            "eval": {
                "micro": {
                    "n_charts": 1,
                    "n_steps": 10,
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
            },
        }
        with (
            mock.patch.object(
                selection_eval.runtime,
                "resolve_device",
                return_value=cuda_dev,
                autospec=True,
            ),
            mock.patch.object(
                selection_eval.models,
                "load_selection_checkpoint",
                return_value=(tiny, dummy_exp, {}),
                autospec=True,
            ),
            mock.patch.object(
                selection_eval.datasets,
                "load_selection_split",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                selection_eval.runtime,
                "compile_for_device",
                return_value=sentinel,
                autospec=True,
            ) as m_cli_cmp,
            mock.patch.object(
                selection_eval,
                "_evaluate_loaded_model",
                return_value=fake_report,
                autospec=True,
            ) as m_eval,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rc = selection_eval.main(
                ["--checkpoint", "a.pt", "--device", "cuda", "--compile"]
            )
        self.assertEqual(rc, 0)
        m_cli_cmp.assert_called_once_with(tiny, cuda_dev, enable=True, dynamic=True)
        self.assertIs(m_eval.call_args.args[0], sentinel)

    def test_audit_train_log_perf_pass_and_warn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pass_log = root / "clean_run" / "train.log"
            pass_log.parent.mkdir(parents=True, exist_ok=True)
            pass_log.write_text(
                "\n".join(
                    [
                        "[ep 001/004] tr_ce=1.8000 val_loss=1.5000 (110.0s data=20.0s gpu=65.0s val=25.0s)",
                        "[ep 002/004] tr_ce=1.2000 val_loss=1.1000 (28.0s data=0.2s gpu=22.0s val=5.8s)",
                        "[ep 003/004] tr_loss=1.4000 tr_ce=1.0500 (22.1s data=0.1s gpu=22.0s val=0.0s)",
                        "[ep 004/004] tr_ce=0.9800 val_loss=1.0100 (28.5s data=0.3s gpu=22.0s val=6.2s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep_pass = audit_train_log_perf.audit_train_log_perf(pass_log)
            self.assertEqual(rep_pass["status"], "PASS")
            self.assertEqual(rep_pass["reasons"], [])
            self.assertEqual(rep_pass["epochs_parsed"], 4)
            self.assertEqual(rep_pass["steady_epochs"], 3)
            self.assertAlmostEqual(rep_pass["median_steady_gpu_s"], 22.0)
            self.assertAlmostEqual(rep_pass["median_steady_val_s"], 6.0)
            out_pass = io.StringIO()
            with contextlib.redirect_stdout(out_pass):
                rc_pass = audit_train_log_perf.main([str(pass_log), "--strict"])
            self.assertEqual(rc_pass, 0)
            self.assertIn("[perf-audit] PASS", out_pass.getvalue())

            warn_log = root / "bad_run" / "train.log"
            warn_log.parent.mkdir(parents=True, exist_ok=True)
            warn_log.write_text(
                "\n".join(
                    [
                        "[WARN] torch.compile failed on cuda; falling back to eager (err)",
                        "torch._dynamo hit config.recompile_limit (8)",
                        "[ep 001/004] tr_ce=1.8000 val_loss=1.5000 (90.0s data=1.0s gpu=75.0s val=14.0s)",
                        "[ep 002/004] tr_ce=1.3000 val_loss=1.2000 (25.0s data=0.2s gpu=20.0s val=4.8s)",
                        "[ep 003/004] tr_loss=1.4000 tr_ce=1.1000 (20.0s data=4.5s gpu=15.5s val=0.0s)",
                        "[ep 004/004] tr_ce=1.0000 val_loss=1.0500 (52.0s data=0.2s gpu=20.0s val=31.8s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep_warn = audit_train_log_perf.audit_train_log_perf(warn_log)
            self.assertEqual(rep_warn["status"], "WARN")
            self.assertEqual(rep_warn["recompile_limit_count"], 1)
            self.assertEqual(rep_warn["eager_fallback_count"], 1)
            self.assertEqual(rep_warn["val_gt_gpu_epochs"], [4])
            self.assertEqual(rep_warn["data_stall_epochs"], [3])
            out_warn = io.StringIO()
            with contextlib.redirect_stdout(out_warn):
                rc_warn_default = audit_train_log_perf.main([str(warn_log), "--json"])
            self.assertEqual(rc_warn_default, 0)
            parsed_json = json.loads(out_warn.getvalue())
            self.assertEqual(parsed_json["status"], "WARN")
            with contextlib.redirect_stdout(io.StringIO()):
                rc_warn_strict = audit_train_log_perf.main([str(warn_log), "--strict"])
            self.assertEqual(rc_warn_strict, 1)

            with self.assertRaises(FileNotFoundError):
                audit_train_log_perf.audit_train_log_perf(root / "missing.log")

            # First val_slot_f1 epoch (e.g. eval_slot_f1_every=2) compile warmup passes
            # when later eval epochs confirm steady val <= gpu, yet still warns if >180s
            # or if steady val remains slower than gpu.
            first_eval_compile_log = root / "first_eval_compile" / "train.log"
            first_eval_compile_log.parent.mkdir(parents=True, exist_ok=True)
            first_eval_compile_log.write_text(
                "\n".join(
                    [
                        "[ep 001/004] loss=1.00000 val_loss=0.20907 lr=1.00e-04 (367.62s data=0.03s gpu=321.97s val=45.59s)",
                        "[ep 002/004] loss=0.63990 val_loss=0.23301 val_slot_f1=0.6692(0.7071) lr=2.20e-04 (89.51s data=0.03s gpu=35.43s val=54.04s)",
                        "[ep 003/004] loss=0.53988 val_loss=0.21348 lr=2.19e-04 (37.10s data=0.03s gpu=35.64s val=1.42s)",
                        "[ep 004/004] loss=0.40532 val_loss=0.19183 val_slot_f1=0.7341(0.7415) lr=2.18e-04 (40.01s data=0.03s gpu=35.73s val=4.23s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep_first_eval = audit_train_log_perf.audit_train_log_perf(
                first_eval_compile_log
            )
            self.assertEqual(rep_first_eval["status"], "PASS")
            self.assertEqual(rep_first_eval["val_gt_gpu_epochs"], [])

            huge_first_eval_log = root / "huge_first_eval" / "train.log"
            huge_first_eval_log.parent.mkdir(parents=True, exist_ok=True)
            huge_first_eval_log.write_text(
                "\n".join(
                    [
                        "[ep 001/004] loss=1.00000 val_loss=0.20907 lr=1.00e-04 (367.62s data=0.03s gpu=321.97s val=45.59s)",
                        "[ep 002/004] loss=0.63990 val_loss=0.23301 val_slot_f1=0.6692(0.7071) lr=2.20e-04 (255.00s data=0.03s gpu=35.00s val=219.97s)",
                        "[ep 004/004] loss=0.40532 val_loss=0.19183 val_slot_f1=0.7341(0.7415) lr=2.18e-04 (40.01s data=0.03s gpu=35.73s val=4.23s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep_huge = audit_train_log_perf.audit_train_log_perf(huge_first_eval_log)
            self.assertEqual(rep_huge["status"], "WARN")
            self.assertTrue(
                any(
                    r.startswith("first_slot_f1_val>180s(") for r in rep_huge["reasons"]
                )
            )

            persistent_slow_eval_log = root / "persistent_slow_eval" / "train.log"
            persistent_slow_eval_log.parent.mkdir(parents=True, exist_ok=True)
            persistent_slow_eval_log.write_text(
                "\n".join(
                    [
                        "[ep 001/004] loss=1.00000 val_loss=0.20907 lr=1.00e-04 (120.0s data=0.03s gpu=100.0s val=19.97s)",
                        "[ep 002/004] loss=0.63990 val_loss=0.23301 val_slot_f1=0.6692(0.7071) lr=2.20e-04 (85.00s data=0.03s gpu=35.00s val=49.97s)",
                        "[ep 004/004] loss=0.40532 val_loss=0.19183 val_slot_f1=0.7341(0.7415) lr=2.18e-04 (80.00s data=0.03s gpu=35.00s val=44.97s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep_slow = audit_train_log_perf.audit_train_log_perf(
                persistent_slow_eval_log
            )
            self.assertEqual(rep_slow["status"], "WARN")
            self.assertEqual(rep_slow["val_gt_gpu_epochs"], [2, 4])

    @contextlib.contextmanager
    def _capture_dynamo_logs(self):
        dynamo_log = logging.getLogger("torch._dynamo")
        records: list[str] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record.getMessage())

        handler = _Capture()
        dynamo_log.addHandler(handler)
        try:
            yield records
        finally:
            dynamo_log.removeHandler(handler)
            torch._dynamo.reset()

    def test_ddcl_dynamo_zero_unexpected_recompile_limit(self) -> None:
        if not hasattr(torch, "_dynamo"):
            self.skipTest("torch._dynamo unavailable")

        torch.manual_seed(13)
        ddcl_cfg = _build_small_ddcl_cfg()
        ddcl_mdl = models.build_selection_model(ddcl_cfg)
        ddcl_mdl.eval()
        b, ctx, k_tgt, aud_s, k_m = 1, 8, 2, 2, 2
        ddcl_inputs = (
            torch.randint(1, constants.VOCAB_SIZE, (b, ctx)),
            torch.randn(b, ctx, ddcl_mdl.aux_dim),
        )
        ddcl_kw = {
            "past_audio": torch.randn(b, k_tgt, aud_s, 2, 16),
            "future_audio": torch.randn(b, k_tgt, aud_s, 2, 16),
            "future_rhythm": torch.randn(
                b, k_tgt, aud_s, constants.DDCL_FUTURE_RHYTHM_DIM
            ),
            "motif_cand_feats": torch.randn(
                b, k_tgt, k_m, constants.MOTIF_V3_CAND_PLUS_DIM
            ),
            "motif_cand_targets": torch.randint(
                0, constants.VOCAB_SIZE, (b, k_tgt, k_m, 4)
            ),
            "motif_cand_valid": torch.ones((b, k_tgt, k_m), dtype=torch.bool),
            "return_future": True,
            "target_steps": k_tgt,
        }
        with self._capture_dynamo_logs() as records:
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            compiled_ddcl = torch.compile(ddcl_mdl, backend="eager", dynamic=True)
            with torch.no_grad():
                for _ in range(2):
                    out = compiled_ddcl(*ddcl_inputs, **ddcl_kw)
                    self.assertIn("logits", out)
            self.assertGreaterEqual(
                int(torch._dynamo.utils.counters["stats"]["unique_graphs"]), 1
            )
            # Only PyTorch's intentional nn.LSTM boundary breaks are expected on DDCL.
            for reason_txt in torch._dynamo.utils.counters["graph_break"]:
                self.assertTrue(
                    ("LSTM" in reason_txt)
                    or ("RNN" in reason_txt)
                    or ("step_unsupported" in reason_txt),
                    f"Unexpected DDCL dynamo graph break: {reason_txt}",
                )
        self.assertFalse(any("recompile_limit" in msg for msg in records))

    def test_k4_gla_dynamo_fullgraph_zero_graph_breaks(self) -> None:
        if not hasattr(torch, "_dynamo"):
            self.skipTest("torch._dynamo unavailable")

        torch.manual_seed(13)
        b, seq_len, k_m = 1, 8, 2
        k4_gla_cfg = _build_small_k4_gla_cfg()
        k4_gla_mdl = models.build_selection_model(k4_gla_cfg)
        self.assertIsInstance(k4_gla_mdl, gla_model.K4StreamGlaSelectionModel)
        k4_gla_mdl.eval()
        gla_inputs = (
            torch.randint(1, constants.VOCAB_SIZE, (b, seq_len)),
            torch.randn(b, seq_len, k4_gla_mdl.aux_dim),
        )
        gla_kw = {
            "step_audio": torch.randn(b, seq_len, 2, 16),
            "valid_mask": torch.ones((b, seq_len), dtype=torch.bool),
            "motif_cand_feats": torch.randn(
                b, seq_len, k_m, constants.MOTIF_V3_CAND_PLUS_DIM
            ),
            "motif_cand_targets": torch.randint(
                0, constants.VOCAB_SIZE, (b, seq_len, k_m, 4)
            ),
            "motif_cand_valid": torch.ones((b, seq_len, k_m), dtype=torch.bool),
        }
        with self._capture_dynamo_logs() as records:
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            compiled_gla = torch.compile(
                k4_gla_mdl, backend="eager", dynamic=True, fullgraph=True
            )
            with torch.no_grad():
                for _ in range(2):
                    out = compiled_gla(*gla_inputs, **gla_kw)
                    self.assertIn("logits", out)
            self.assertGreaterEqual(
                int(torch._dynamo.utils.counters["stats"]["unique_graphs"]), 1
            )
            self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 0)
        self.assertFalse(any("recompile_limit" in msg for msg in records))


if __name__ == "__main__":
    unittest.main()
