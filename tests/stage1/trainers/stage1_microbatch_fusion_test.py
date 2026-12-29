from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, datasets
from stepcovnet.stage1.trainers import (
    loop,
    model_builder,
    step_exec,
)


def _make_axial_exp(
    *,
    batch_size: int = 2,
    grad_accum: int = 2,
    steps_per_epoch: int = 8,
    epoch: int = 2,
    rdrop_kl_weight: float = 0.0,
    beat_aux_head: bool = True,
    subbeat_skip: bool = True,
    model_arch: str = "stage1_axial_2d",
    mixed_precision: bool = True,
) -> config.ItgptExperimentConfig:
    return config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            n_frames_per_beat=48,
            max_beats=128,
            batch_size=batch_size,
            difficulty_source="density",
        ),
        model=config.ItgptModelConfig(
            model_arch=model_arch,
            d_model=16,
            n_heads=2,
            n_enc_layers=2,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            gla_chunk_size=4,
            beat_aux_head=beat_aux_head,
            use_subbeat_skip=subbeat_skip,
        ),
        run=config.ItgptRunConfig(
            epoch=epoch,
            steps_per_epoch=steps_per_epoch,
            validation_steps=1,
            eval_slot_f1_every=0,
            backup_every_epochs=0,
            gradient_accumulation_steps=grad_accum,
            warmup_epochs=1 if epoch > 1 else 0,
            lr_schedule=constants.LR_SCHEDULE_COSINE,
            learning_rate=1e-3,
            min_learning_rate=1e-5,
            beat_aux_loss_weight=0.15 if beat_aux_head else 0.0,
            rdrop_kl_weight=rdrop_kl_weight,
            mixed_precision=mixed_precision,
        ),
    )


def test_resolve_vram_microbatch_fusion_matrix() -> None:
    """Verify fusion triggers only on >=20 GiB AMP CUDA with ample free VRAM and even ga/spe."""
    clean_env = {
        model_builder.ENV_DISABLE_MICROBATCH_FUSION: "",
        model_builder.ENV_FORCE_AXIAL2D_24G_FUSION: "",
    }
    with mock.patch.dict("os.environ", clean_env, clear=False):
        # L4 22 GiB with ample free VRAM fuses bs=2, ga=2, spe=800 -> bs=4, ga=1, spe=400.
        assert model_builder.resolve_vram_microbatch_fusion(
            batch_size=2,
            grad_accum=2,
            steps_per_epoch=800,
            device_type="cuda",
            is_tpu=False,
            total_vram_gib=22.03,
            free_vram_gib=21.2,
            amp_dtype=torch.bfloat16,
        ) == (4, 1, 400, 2)

        # A100 40 GiB with unknown free VRAM fuses ga=4 -> ga=2.
        assert model_builder.resolve_vram_microbatch_fusion(
            batch_size=2,
            grad_accum=4,
            steps_per_epoch=800,
            device_type="cuda",
            is_tpu=False,
            total_vram_gib=40.0,
            free_vram_gib=None,
            amp_dtype=torch.bfloat16,
        ) == (4, 2, 400, 2)

        # Opt-out env disables fusion.
        assert model_builder.resolve_vram_microbatch_fusion(
            batch_size=2,
            grad_accum=2,
            steps_per_epoch=800,
            device_type="cuda",
            is_tpu=False,
            total_vram_gib=22.03,
            free_vram_gib=21.2,
            amp_dtype=torch.bfloat16,
            disable_env="1",
        ) == (2, 2, 800, 1)

        with mock.patch.dict(
            "os.environ", {model_builder.ENV_DISABLE_MICROBATCH_FUSION: "true"}
        ):
            assert model_builder.resolve_vram_microbatch_fusion(
                batch_size=2,
                grad_accum=2,
                steps_per_epoch=800,
                device_type="cuda",
                is_tpu=False,
                total_vram_gib=22.03,
                free_vram_gib=21.2,
                amp_dtype=torch.bfloat16,
            ) == (2, 2, 800, 1)

        # R-Drop, pure fp32 (None or torch.float32), mid-VRAM unknown free, bs*2>4, long multi-SSL Axial2D -> no-op.
        assert model_builder.resolve_vram_microbatch_fusion(
            batch_size=2,
            grad_accum=2,
            steps_per_epoch=800,
            device_type="cuda",
            is_tpu=False,
            total_vram_gib=40.0,
            free_vram_gib=38.0,
            amp_dtype=torch.bfloat16,
            rdrop_enabled=True,
        ) == (2, 2, 800, 1)
        for fp32_dtype in (None, torch.float32):
            assert model_builder.resolve_vram_microbatch_fusion(
                batch_size=2,
                grad_accum=2,
                steps_per_epoch=800,
                device_type="cuda",
                is_tpu=False,
                total_vram_gib=40.0,
                free_vram_gib=38.0,
                amp_dtype=fp32_dtype,
            ) == (2, 2, 800, 1)
        # Fail closed when free_vram_gib is unknown on < 36 GiB GPUs.
        assert model_builder.resolve_vram_microbatch_fusion(
            batch_size=2,
            grad_accum=2,
            steps_per_epoch=800,
            device_type="cuda",
            is_tpu=False,
            total_vram_gib=22.03,
            free_vram_gib=None,
            amp_dtype=torch.bfloat16,
        ) == (2, 2, 800, 1)
        # Cap fused bs at 4 on < 36 GiB GPUs.
        assert model_builder.resolve_vram_microbatch_fusion(
            batch_size=4,
            grad_accum=2,
            steps_per_epoch=800,
            device_type="cuda",
            is_tpu=False,
            total_vram_gib=22.03,
            free_vram_gib=21.2,
            amp_dtype=torch.bfloat16,
        ) == (4, 2, 800, 1)
        # Long multi-SSL Axial2D on < 36 GiB skips unless explicitly forced for canary.
        assert model_builder.resolve_vram_microbatch_fusion(
            batch_size=2,
            grad_accum=2,
            steps_per_epoch=800,
            device_type="cuda",
            is_tpu=False,
            total_vram_gib=22.03,
            free_vram_gib=21.2,
            amp_dtype=torch.bfloat16,
            model_arch=constants.MODEL_ARCH_STAGE1_AXIAL_2D,
            max_beats=1024,
            multi_ssl=True,
        ) == (2, 2, 800, 1)
        assert model_builder.resolve_vram_microbatch_fusion(
            batch_size=2,
            grad_accum=2,
            steps_per_epoch=800,
            device_type="cuda",
            is_tpu=False,
            total_vram_gib=22.03,
            free_vram_gib=21.2,
            amp_dtype=torch.bfloat16,
            model_arch=constants.MODEL_ARCH_STAGE1_AXIAL_2D,
            max_beats=1024,
            multi_ssl=True,
            force_axial2d_24g_env="1",
        ) == (4, 1, 400, 2)
        with mock.patch.dict(
            "os.environ", {model_builder.ENV_FORCE_AXIAL2D_24G_FUSION: "1"}
        ):
            assert model_builder.resolve_vram_microbatch_fusion(
                batch_size=2,
                grad_accum=2,
                steps_per_epoch=800,
                device_type="cuda",
                is_tpu=False,
                total_vram_gib=22.03,
                free_vram_gib=21.2,
                amp_dtype=torch.bfloat16,
                model_arch=constants.MODEL_ARCH_STAGE1_AXIAL_2D,
                max_beats=1024,
                multi_ssl=True,
            ) == (4, 1, 400, 2)
        assert model_builder.resolve_vram_microbatch_fusion(
            batch_size=2,
            grad_accum=2,
            steps_per_epoch=800,
            device_type="cuda",
            is_tpu=False,
            total_vram_gib=40.0,
            free_vram_gib=38.0,
            amp_dtype=torch.bfloat16,
            model_arch=constants.MODEL_ARCH_STAGE1_AXIAL_2D,
            max_beats=1024,
            multi_ssl=True,
        ) == (4, 1, 400, 2)

        # CPU, TPU, T4 (14.56 GiB), RTX 2080 (8 GiB), None VRAM, low free VRAM -> no-op.
        for kw in (
            {"device_type": "cpu", "is_tpu": False, "total_vram_gib": 24.0},
            {"device_type": "cuda", "is_tpu": True, "total_vram_gib": 24.0},
            {"device_type": "cuda", "is_tpu": False, "total_vram_gib": None},
            {"device_type": "cuda", "is_tpu": False, "total_vram_gib": 14.56},
            {"device_type": "cuda", "is_tpu": False, "total_vram_gib": 8.0},
            {
                "device_type": "cuda",
                "is_tpu": False,
                "total_vram_gib": 22.03,
                "free_vram_gib": 12.0,
            },
        ):
            assert model_builder.resolve_vram_microbatch_fusion(
                batch_size=2,
                grad_accum=2,
                steps_per_epoch=800,
                amp_dtype=torch.bfloat16,
                **kw,  # type: ignore[arg-type]
            ) == (2, 2, 800, 1)

        # grad_accum=1, odd grad_accum, odd steps_per_epoch -> no-op.
        for ga, spe in ((1, 800), (3, 800), (2, 801), (2, 1)):
            assert model_builder.resolve_vram_microbatch_fusion(
                batch_size=2,
                grad_accum=ga,
                steps_per_epoch=spe,
                device_type="cuda",
                is_tpu=False,
                total_vram_gib=22.03,
                free_vram_gib=21.2,
                amp_dtype=torch.bfloat16,
            ) == (2, ga, spe, 1)


def _run_mocked_cuda_loop(
    exp: config.ItgptExperimentConfig,
    chart: ddcl_datasets.DdclChart,
    *,
    total_vram_gib: float,
    free_vram_gib: float | Exception,
    captured_calls: list[dict[str, Any]],
) -> str:
    fake_cuda = torch.device("cuda", 0)

    def _fake_run_train_epoch(
        **kwargs: Any,
    ) -> tuple[float, int, float, float, None, None]:
        captured_calls.append(dict(kwargs))
        gs = int(kwargs["global_step"])
        spe = int(kwargs["steps_per_epoch"])
        stride = int(kwargs["global_step_stride"])
        return 0.5, gs + spe * stride, 0.01, 0.02, None, None

    mem_get_info_kw: dict[str, Any] = (
        {"side_effect": free_vram_gib}
        if isinstance(free_vram_gib, Exception)
        else {
            "return_value": (
                int(free_vram_gib * (1024**3)),
                int(total_vram_gib * (1024**3)),
            )
        }
    )
    buf = io.StringIO()
    with (
        mock.patch.object(
            datasets, "load_split_charts", return_value=[chart], autospec=True
        ),
        mock.patch.object(
            runtime, "resolve_device", return_value=fake_cuda, autospec=True
        ),
        mock.patch.object(
            runtime,
            "configure_cuda_performance",
            return_value=total_vram_gib >= 20.0,
            autospec=True,
        ),
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda, "is_bf16_supported", return_value=True, autospec=True
        ),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(
                total_memory=int(total_vram_gib * (1024**3)),
                major=8 if total_vram_gib >= 20.0 else 7,
                minor=9 if total_vram_gib >= 20.0 else 5,
            ),
            autospec=True,
        ),
        mock.patch.object(torch.cuda, "mem_get_info", autospec=True, **mem_get_info_kw),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0, autospec=True),
        mock.patch.object(torch.cuda, "empty_cache", autospec=True),
        mock.patch.object(torch.cuda, "reset_peak_memory_stats", autospec=True),
        mock.patch.object(
            loop.cuda_prefetch,
            "should_use_cuda_async_prefetch",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(torch.nn.Module, "to", lambda self, *a, **kw: self),
        mock.patch.object(
            step_exec,
            "run_train_epoch",
            side_effect=_fake_run_train_epoch,
            autospec=True,
        ),
        mock.patch.object(
            loop.eval_hooks, "run_val_loss_pass", return_value=0.4, autospec=True
        ),
        mock.patch.object(
            loop.eval_hooks,
            "evaluate_final_checkpoints",
            return_value=None,
            autospec=True,
        ),
        contextlib.redirect_stdout(buf),
    ):
        loop.train_placement(exp, device="cuda:0")
    return buf.getvalue()


def test_loop_logs_fusion_banner_and_preserves_sample_update_parity() -> None:
    """train_placement fuses AMP micro-batches on >=20 GiB CUDA and fails closed on <36 GiB."""
    clean_env = {
        model_builder.ENV_DISABLE_MICROBATCH_FUSION: "",
        model_builder.ENV_FORCE_AXIAL2D_24G_FUSION: "",
    }
    chart = ddcl_datasets.DdclChart(
        song_key="pack/song_f",
        difficulty="easy",
        meter=5,
        beat_audio=np.zeros((6, 48, 16), dtype=np.float32),
        stream=np.zeros((6, ddcl_constants.STREAM_DIM), dtype=np.float32),
        slots=np.zeros((6, constants.N_SLOTS), dtype=np.float32),
        memlen=0,
    )
    captured_calls: list[dict[str, Any]] = []
    with (
        tempfile.TemporaryDirectory() as tmp,
        mock.patch.dict("os.environ", clean_env, clear=False),
    ):
        out_dir = pathlib.Path(tmp) / "out"
        exp = _make_axial_exp(batch_size=2, grad_accum=2, steps_per_epoch=4, epoch=1)
        exp.run.model_output_dir = str(out_dir)
        exp.run.callback_root_dir = str(pathlib.Path(tmp) / "cb")
        exp.run.model_name = "fused_toy"

        # Case 1: L4 with 21.0 GiB free -> fuses 2->4, ga 2->1, spe 4->2.
        out_text = _run_mocked_cuda_loop(
            exp,
            chart,
            total_vram_gib=22.03,
            free_vram_gib=21.0,
            captured_calls=captured_calls,
        )
        assert (
            "[stage1-perf] fused micro-batch: bs 2->4, grad_accum 2->1, steps_per_epoch 4->2"
            in out_text
        )
        assert "samples/ep=8, updates/ep=2, vram=22.0 GiB, free=21.0 GiB" in out_text
        assert captured_calls[-1]["steps_per_epoch"] == 2
        assert captured_calls[-1]["grad_accum"] == 1
        assert captured_calls[-1]["global_step_stride"] == 2
        assert captured_calls[-1]["mark_dynamic_inputs"] is False

        # Case 1b: Ceiling-division updates/ep=2 for ga=4, spe=6 -> ga=2, spe=3.
        exp_ceil = _make_axial_exp(
            batch_size=2, grad_accum=4, steps_per_epoch=6, epoch=1
        )
        exp_ceil.run.model_output_dir = str(out_dir)
        exp_ceil.run.callback_root_dir = str(pathlib.Path(tmp) / "cb")
        exp_ceil.run.model_name = "fused_ceil"
        out_ceil = _run_mocked_cuda_loop(
            exp_ceil,
            chart,
            total_vram_gib=22.03,
            free_vram_gib=21.0,
            captured_calls=captured_calls,
        )
        assert "samples/ep=12, updates/ep=2, vram=22.0 GiB, free=21.0 GiB" in out_ceil

        # Case 1c: mixed_precision=False (amp_dtype=None) -> pure fp32 never fuses.
        exp_fp32 = _make_axial_exp(
            batch_size=2,
            grad_accum=2,
            steps_per_epoch=4,
            epoch=1,
            mixed_precision=False,
        )
        exp_fp32.run.model_output_dir = str(out_dir)
        exp_fp32.run.callback_root_dir = str(pathlib.Path(tmp) / "cb")
        exp_fp32.run.model_name = "unfused_fp32"
        out_fp32 = _run_mocked_cuda_loop(
            exp_fp32,
            chart,
            total_vram_gib=40.0,
            free_vram_gib=38.0,
            captured_calls=captured_calls,
        )
        assert "[stage1-perf] fused micro-batch" not in out_fp32

        # Case 1d: get_device_properties raises RuntimeError -> skips mem_get_info and fusion.
        buf_dp = io.StringIO()
        with (
            mock.patch.object(
                datasets, "load_split_charts", return_value=[chart], autospec=True
            ),
            mock.patch.object(
                runtime,
                "resolve_device",
                return_value=torch.device("cuda", 0),
                autospec=True,
            ),
            mock.patch.object(
                runtime, "configure_cuda_performance", return_value=True, autospec=True
            ),
            mock.patch.object(
                runtime,
                "resolve_amp_dtype",
                return_value=torch.bfloat16,
                autospec=True,
            ),
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=RuntimeError("no props"),
                autospec=True,
            ),
            mock.patch.object(torch.cuda, "mem_get_info", autospec=True) as mem_spy,
            mock.patch.object(
                loop.cuda_prefetch,
                "should_use_cuda_async_prefetch",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(torch.nn.Module, "to", lambda self, *a, **kw: self),
            mock.patch.object(
                step_exec,
                "run_train_epoch",
                return_value=(0.5, 4, 0.01, 0.02, None, None),
                autospec=True,
            ),
            mock.patch.object(
                loop.eval_hooks, "run_val_loss_pass", return_value=0.4, autospec=True
            ),
            mock.patch.object(
                loop.eval_hooks,
                "evaluate_final_checkpoints",
                return_value=None,
                autospec=True,
            ),
            contextlib.redirect_stdout(buf_dp),
        ):
            loop.train_placement(exp, device="cuda:0")
        assert mem_spy.call_count == 0
        assert "[stage1-perf] fused micro-batch" not in buf_dp.getvalue()

        # Case 2: mem_get_info raises RuntimeError on 22.03 GiB L4 -> fails closed (no fusion).
        captured_calls.clear()
        out_text2 = _run_mocked_cuda_loop(
            exp,
            chart,
            total_vram_gib=22.03,
            free_vram_gib=RuntimeError("no info"),
            captured_calls=captured_calls,
        )
        assert "[stage1-perf] fused micro-batch" not in out_text2
        assert captured_calls[-1]["steps_per_epoch"] == 4
        assert captured_calls[-1]["grad_accum"] == 2
        assert captured_calls[-1]["global_step_stride"] == 1

        # Case 2b: mem_get_info raises RuntimeError on 40.0 GiB A100 -> fuses with free=unknown.
        captured_calls.clear()
        out_text2b = _run_mocked_cuda_loop(
            exp,
            chart,
            total_vram_gib=40.0,
            free_vram_gib=RuntimeError("no info"),
            captured_calls=captured_calls,
        )
        assert "free=unknown" in out_text2b
        assert "samples/ep=8, updates/ep=2, vram=40.0 GiB, free=unknown" in out_text2b

        # Case 3: T4 (14.56 GiB) -> no fusion banner, stride=1.
        captured_calls.clear()
        out_text3 = _run_mocked_cuda_loop(
            exp,
            chart,
            total_vram_gib=14.56,
            free_vram_gib=14.0,
            captured_calls=captured_calls,
        )
        assert "[stage1-perf] fused micro-batch" not in out_text3
        assert captured_calls[-1]["steps_per_epoch"] == 4
        assert captured_calls[-1]["grad_accum"] == 2
        assert captured_calls[-1]["global_step_stride"] == 1
