from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import torch

from stepcovnet.stage1 import config as s1_config
from stepcovnet.stage1.trainers import profile_step


class _FakeAvgList(list):
    def table(self, *, sort_by: str, row_limit: int) -> str:
        return f"table({sort_by},{row_limit})"


class _FakeProfilerCtx:
    def __init__(self, rows: list[types.SimpleNamespace]) -> None:
        self._rows = rows

    def __enter__(self) -> _FakeProfilerCtx:
        return self

    def __exit__(self, *_a: object) -> None:
        return None

    def key_averages(self) -> _FakeAvgList:
        return _FakeAvgList(self._rows)


class _ToyProfileModel(torch.nn.Module):
    def __init__(self, *, emit_aux: bool) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(1, 1)
        self.emit_aux = emit_aux

    def to(self, *args: object, **kwargs: object) -> _ToyProfileModel:
        del args, kwargs
        return self

    def forward_with_aux(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, object]]:
        logits = self.proj(inputs["audio"][:, :, 0, :1])
        if not self.emit_aux:
            return logits, {}
        return logits, {
            "detached": torch.zeros(1),
            "meta": 1.0,
            "grad_aux": logits,
        }


class ProfileStepTest(unittest.TestCase):
    def test_detect_slow_cuda_ops_flags_fallbacks_and_ignores_fast_ops(self) -> None:
        clean = profile_step.detect_slow_cuda_ops(
            [("aten::mm", 500_000.0, 100), ("conv1D_NCHW_wgrad_general", 10_000.0, 2)],
            total_cuda_us=1_000_000.0,
        )
        self.assertEqual(clean, [])

        flagged = profile_step.detect_slow_cuda_ops(
            [
                ("conv1D_NCHW_wgrad_general", 237_861.0, 18),
                ("aten::_scaled_dot_product_attention_math", 120_000.0, 6),
                ("custom_wgrad_general_kernel", 200_000.0, 6),
            ],
            total_cuda_us=1_000_000.0,
        )
        self.assertEqual(len(flagged), 3)
        self.assertIn("conv1D_NCHW_wgrad_general", flagged[0])
        self.assertIn("aten::_scaled_dot_product_attention_math", flagged[1])
        self.assertIn("custom_wgrad_general_kernel", flagged[2])

    def test_resolve_feature_dims_and_synthetic_inputs_cover_all_streams(self) -> None:
        base = s1_config.ItgptExperimentConfig(
            dataset=s1_config.ItgptDatasetConfig(training_index_path="dummy.json")
        )
        self.assertEqual(profile_step.resolve_feature_dims(base), (1024, 0, 0))
        base_synth = profile_step.build_synthetic_inputs(
            base,
            batch_size=1,
            n_beats=4,
            feat_dim=16,
            device=torch.device("cpu"),
            audio_dtype=torch.float32,
        )
        self.assertNotIn("transient", base_synth)
        self.assertNotIn("beat_act", base_synth)
        self.assertNotIn("struct_bar", base_synth)
        dual = s1_config.ItgptExperimentConfig(
            dataset=s1_config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=48,
                secondary_mert_cache_suffix=".muq.npy",
                use_beat_this_activations=True,
                use_struct_bar=True,
            ),
            model=s1_config.ItgptModelConfig(
                use_transient_stream=True,
                transient_dim=88,
                use_struct_bar=True,
            ),
        )
        self.assertEqual(profile_step.resolve_feature_dims(dual), (2048, 1024, 0))
        synth = profile_step.build_synthetic_inputs(
            dual,
            batch_size=2,
            n_beats=6,
            feat_dim=2048,
            device=torch.device("cpu"),
            audio_dtype=torch.float32,
        )
        self.assertEqual(tuple(synth["beat_act"].shape), (2, 6, 48, 2))
        self.assertEqual(tuple(synth["struct_bar"].shape), (2, 6, 14))
        self.assertEqual(tuple(synth["transient"].shape), (2, 6, 48, 88))

        tri = s1_config.ItgptExperimentConfig(
            dataset=s1_config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=48,
                secondary_mert_cache_suffix=".muq.npy",
                tertiary_mert_cache_suffix=".mert_l2_6_10_16.npy",
            )
        )
        self.assertEqual(profile_step.resolve_feature_dims(tri), (3072, 1024, 1024))

    def test_main_runs_unmocked_cpu_axial2d_with_struct_bar_beat_act_and_aux(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = pathlib.Path(tmpdir) / "tiny_axial.json"
            cfg = {
                "dataset": {
                    "training_index_path": "dummy.json",
                    "batch_size": 1,
                    "audio_feature_type": "mert",
                    "n_frames_per_beat": 48,
                    "use_beat_this_activations": True,
                    "use_struct_bar": True,
                },
                "model": {
                    "model_arch": "stage1_axial_2d",
                    "d_model": 16,
                    "n_heads": 2,
                    "n_enc_layers": 1,
                    "cnn_hidden": 4,
                    "dropout_rate": 0.0,
                    "drop_path_rate": 0.0,
                    "gla_chunk_size": 2,
                    "use_transient_stream": True,
                    "transient_dim": 32,
                    "use_struct_bar": True,
                    "hold_event_head": True,
                    "beat_aux_head": True,
                },
                "run": {"epoch": 1},
            }
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            rc = profile_step.main(
                [
                    "--config",
                    str(cfg_path),
                    "--beats",
                    "4",
                    "--batch_size",
                    "1",
                    "--iters",
                    "1",
                    "--device",
                    "cpu",
                    "--no_compile",
                ]
            )
            self.assertEqual(rc, 0)

    def test_main_cuda_path_strict_slow_op_and_clean_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = pathlib.Path(tmpdir) / "cuda_tiny.json"
            cfg = {
                "dataset": {
                    "training_index_path": "dummy.json",
                    "batch_size": 1,
                    "audio_feature_type": "mert",
                    "n_frames_per_beat": 48,
                },
                "model": {"model_arch": "stage1_axial_2d"},
                "run": {"epoch": 1, "mixed_precision": True},
            }
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            slow_rows = [
                types.SimpleNamespace(
                    key="conv1D_NCHW_wgrad_general",
                    self_device_time_total=400_000.0,
                    count=12,
                ),
                types.SimpleNamespace(
                    key="aten::mm",
                    self_device_time_total=600_000.0,
                    count=50,
                ),
            ]
            clean_rows = [
                types.SimpleNamespace(
                    key="aten::mm",
                    self_device_time_total=1_000_000.0,
                    count=50,
                )
            ]

            def _cpu_inputs(
                cfg_obj: s1_config.ItgptExperimentConfig,
                *,
                batch_size: int,
                n_beats: int,
                feat_dim: int,
                device: torch.device,
                audio_dtype: torch.dtype,
            ) -> dict[str, torch.Tensor]:
                del cfg_obj, feat_dim, device, audio_dtype
                return {"audio": torch.randn(batch_size, n_beats, 4, 2)}

            with (
                mock.patch.object(
                    profile_step.runtime,
                    "resolve_device",
                    return_value=torch.device("cuda"),
                    autospec=True,
                ),
                mock.patch.object(
                    profile_step.runtime,
                    "resolve_amp_dtype",
                    return_value=torch.bfloat16,
                    autospec=True,
                ),
                mock.patch.object(
                    profile_step.wsl_gpu, "guard_pytorch_gpu_job", autospec=True
                ) as mock_guard,
                mock.patch.object(
                    profile_step.model_builder,
                    "compile_placement_blocks",
                    autospec=True,
                ) as mock_compile,
                mock.patch.object(
                    profile_step.model_builder,
                    "build_model",
                    side_effect=[
                        _ToyProfileModel(emit_aux=True),
                        _ToyProfileModel(emit_aux=False),
                    ],
                    autospec=True,
                ),
                mock.patch.object(
                    profile_step,
                    "build_synthetic_inputs",
                    side_effect=_cpu_inputs,
                    autospec=True,
                ),
                mock.patch.object(
                    torch.amp,
                    "autocast",
                    side_effect=lambda **_kw: contextlib.nullcontext(),
                    autospec=True,
                ),
                mock.patch.object(torch.cuda, "synchronize", autospec=True),
                mock.patch.object(torch.cuda, "reset_peak_memory_stats", autospec=True),
                mock.patch.object(
                    torch.cuda,
                    "max_memory_allocated",
                    return_value=2 * 1024 * 1024,
                    autospec=True,
                ),
                mock.patch.object(
                    torch.profiler,
                    "profile",
                    side_effect=[
                        _FakeProfilerCtx(slow_rows),
                        _FakeProfilerCtx(clean_rows),
                    ],
                    autospec=True,
                ),
            ):
                stderr_buf = io.StringIO()
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(stderr_buf),
                ):
                    rc_strict = profile_step.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--beats",
                            "2",
                            "--iters",
                            "1",
                            "--device",
                            "cuda",
                            "--strict",
                        ]
                    )
                    rc_clean = profile_step.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--beats",
                            "2",
                            "--iters",
                            "1",
                            "--device",
                            "cuda",
                            "--strict",
                        ]
                    )
            self.assertEqual(rc_strict, 2)
            self.assertIn("[PERF WARNING]", stderr_buf.getvalue())
            self.assertEqual(rc_clean, 0)
            self.assertEqual(mock_guard.call_count, 2)
            self.assertEqual(mock_compile.call_count, 2)


if __name__ == "__main__":
    unittest.main()
