from __future__ import annotations

import contextlib
import io
import pathlib
import random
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
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.models.families import axial2d
from stepcovnet.stage1.trainers import (
    loop,
    loss_step,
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


def test_step_exec_global_step_stride_and_mark_dynamic_gating() -> None:
    """Verify LR/global_step parity under stride=2 and gating of mark_dynamic_dims."""
    exp = _make_axial_exp(batch_size=2, grad_accum=2, steps_per_epoch=4, epoch=2)
    mdl = model_builder.build_model(exp, feature_dim=16)
    crit = models.ItgptPlacementLoss()
    opt = model_builder.build_optimizer(mdl, exp.run)
    flags = loss_step.compute_loss_flags(exp)
    bufs = loss_step.build_criterion_buffers(crit, mdl)
    noop_loss = lambda *a, **kw: mdl.onset_head.weight.sum() * 0.0  # noqa: E731
    callables = loss_step.CompiledStepCallables(
        eval_model=mdl,
        forward_logits_fn=lambda inp, **kw: torch.zeros(
            (inp["audio"].shape[0], inp["audio"].shape[1], 48), requires_grad=True
        ),
        forward_aux_fn=lambda inp, **kw: (
            torch.zeros(
                (inp["audio"].shape[0], inp["audio"].shape[1], 48), requires_grad=True
            ),
            None,
        ),
        forward_hold_fn=None,
        loss_from_outputs_fn=noop_loss,
        rdrop_tail_fn=noop_loss,
        forward_and_loss_fn=None,
        self_cond_step_fn=lambda *a, **kw: (None, None),
        val_criterion_fn=noop_loss,
    )

    def _make_batch(
        seq_len: int = 8,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        return (
            {
                "audio": torch.zeros((2, seq_len, 48, 16), dtype=torch.float32),
                "bpm": torch.tensor([[120.0], [120.0]], dtype=torch.float32),
                "difficulty": torch.tensor([[2.0], [2.0]], dtype=torch.float32),
                "beat_mask": torch.ones((2, seq_len), dtype=torch.float32),
            },
            torch.zeros((2, seq_len, 48), dtype=torch.float32),
            torch.ones((2, seq_len), dtype=torch.float32),
        )

    # Unfused (ga=2, spe=4, stride=1) vs fused (ga=1, spe=2, stride=2): exact LR + global_step!
    seen_lrs_unfused: list[float] = []
    seen_lrs_fused: list[float] = []
    orig_set_lr = model_builder.set_optimizer_lr
    orig_resolve_hook = step_exec.common.resolve_facade_hook

    def _spy_set_lr(sink: list[float]) -> Any:
        def _fn(name: str, default: Any, **kw: Any) -> Any:
            if name == "set_optimizer_lr":

                def _wrapped(o: torch.optim.Optimizer, lr: float) -> None:
                    sink.append(lr)
                    orig_set_lr(o, lr)

                return _wrapped
            return orig_resolve_hook(name, default, **kw)

        return _fn

    with mock.patch.object(
        step_exec.common,
        "resolve_facade_hook",
        side_effect=_spy_set_lr(seen_lrs_unfused),
        autospec=True,
    ):
        _, gs_unfused, _, _, _, _ = step_exec.run_train_epoch(
            epoch_num=1,
            steps_per_epoch=4,
            train_iter=iter([_make_batch() for _ in range(4)]),
            raw_model=mdl,
            optimizer=opt,
            scaler=torch.amp.GradScaler("cuda", enabled=False),  # type: ignore[attr-defined]
            ema=None,
            experiment=exp,
            flags=flags,
            callables=callables,
            buffers=bufs,
            forward_and_loss_holder=[None],
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            audio_dtype=torch.float32,
            use_grad_scaler=False,
            silence_neg_prob=0.0,
            silence_rng=random.Random(0),
            self_cond_rng=random.Random(0),
            grad_accum=2,
            clipnorm=1.0,
            tpu_sync_every=1,
            global_step=0,
            global_step_stride=1,
            mark_dynamic_inputs=False,
        )
    with mock.patch.object(
        step_exec.common,
        "resolve_facade_hook",
        side_effect=_spy_set_lr(seen_lrs_fused),
        autospec=True,
    ):
        _, gs_fused, _, _, _, _ = step_exec.run_train_epoch(
            epoch_num=1,
            steps_per_epoch=2,
            train_iter=iter([_make_batch() for _ in range(2)]),
            raw_model=mdl,
            optimizer=opt,
            scaler=torch.amp.GradScaler("cuda", enabled=False),  # type: ignore[attr-defined]
            ema=None,
            experiment=exp,
            flags=flags,
            callables=callables,
            buffers=bufs,
            forward_and_loss_holder=[None],
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            audio_dtype=torch.float32,
            use_grad_scaler=False,
            silence_neg_prob=0.0,
            silence_rng=random.Random(0),
            self_cond_rng=random.Random(0),
            grad_accum=1,
            clipnorm=1.0,
            tpu_sync_every=1,
            global_step=0,
            global_step_stride=2,
            mark_dynamic_inputs=False,
        )
    assert gs_unfused == 4
    assert gs_fused == 4
    assert seen_lrs_fused == [seen_lrs_unfused[1], seen_lrs_unfused[3]]

    # Matching fixed_pad_bucket skips ONLY dim 1 (keeps dim 0 marked for B/R-Drop/tail).
    with mock.patch.object(runtime, "mark_dynamic_dims", autospec=True) as mark_spy:
        step_exec.run_train_epoch(
            epoch_num=1,
            steps_per_epoch=1,
            train_iter=iter([_make_batch(seq_len=8)]),
            raw_model=mdl,
            optimizer=opt,
            scaler=torch.amp.GradScaler("cuda", enabled=False),  # type: ignore[attr-defined]
            ema=None,
            experiment=exp,
            flags=flags,
            callables=callables,
            buffers=bufs,
            forward_and_loss_holder=[None],
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            audio_dtype=torch.float32,
            use_grad_scaler=False,
            silence_neg_prob=0.0,
            silence_rng=random.Random(0),
            self_cond_rng=random.Random(0),
            grad_accum=1,
            clipnorm=1.0,
            tpu_sync_every=1,
            global_step=0,
            mark_dynamic_inputs=True,
            fixed_pad_bucket=8,
        )
        assert mark_spy.call_count > 0
        assert all(c.args[1] == (0,) for c in mark_spy.call_args_list)

    with mock.patch.object(runtime, "mark_dynamic_dims", autospec=True) as mark_spy:
        step_exec.run_train_epoch(
            epoch_num=1,
            steps_per_epoch=1,
            train_iter=iter([_make_batch(seq_len=12)]),
            raw_model=mdl,
            optimizer=opt,
            scaler=torch.amp.GradScaler("cuda", enabled=False),  # type: ignore[attr-defined]
            ema=None,
            experiment=exp,
            flags=flags,
            callables=callables,
            buffers=bufs,
            forward_and_loss_holder=[None],
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            audio_dtype=torch.float32,
            use_grad_scaler=False,
            silence_neg_prob=0.0,
            silence_rng=random.Random(0),
            self_cond_rng=random.Random(0),
            grad_accum=1,
            clipnorm=1.0,
            tpu_sync_every=1,
            global_step=0,
            mark_dynamic_inputs=True,
            fixed_pad_bucket=8,
        )
        assert mark_spy.call_count > 0
        assert all(c.args[1] == (0, 1) for c in mark_spy.call_args_list)

    # compute_batch_loss with mark_dynamic_inputs=False skips aug + rdrop + standard marks.
    with mock.patch.object(runtime, "mark_dynamic_dims", autospec=True) as mark_spy:
        exp_aug = _make_axial_exp(batch_size=2, grad_accum=1, rdrop_kl_weight=0.5)
        exp_aug.run.intro_crop_prob = 1.0
        exp_aug.model.tempo_octave_aug_prob = 1.0
        exp_aug.model.beat_grid_jitter_max_frames = 1
        exp_aug.run.stems_drum_dropout_prob = 1.0
        exp_aug.model.use_hierarchical_cascade = True
        flags_aug = loss_step.compute_loss_flags(exp_aug)
        inp, sl, mk = _make_batch(seq_len=8)
        inp["transient"] = torch.zeros((2, 8, 48, 32), dtype=torch.float32)
        inp["parent_probs"] = torch.zeros((2, 8, 48), dtype=torch.float32)
        step_exec.compute_batch_loss(
            inputs=inp,
            slots=sl,
            mask=mk,
            hold_slots=None,
            teacher_probs=None,
            teacher_mask=None,
            flags=flags_aug,
            callables=callables,
            buffers=bufs,
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            self_cond_rng=random.Random(0),
            forward_and_loss_holder=[None],
            subslot_offsets=torch.zeros((2, 8, 48), dtype=torch.float32),
            training=True,
            mark_dynamic_inputs=False,
        )
        assert mark_spy.call_count == 0

    # compute_batch_loss with mark_dynamic_inputs=True and dynamic_dims=(0,) forwards (0,).
    with mock.patch.object(runtime, "mark_dynamic_dims", autospec=True) as mark_spy:
        exp_dyn = _make_axial_exp(batch_size=2, grad_accum=1, rdrop_kl_weight=0.5)
        exp_dyn.run.stems_drum_dropout_prob = 1.0
        exp_dyn.model.use_hierarchical_cascade = True
        flags_dyn = loss_step.compute_loss_flags(exp_dyn)
        inp_d, sl_d, mk_d = _make_batch(seq_len=8)
        inp_d["transient"] = torch.zeros((2, 8, 48, 32), dtype=torch.float32)
        inp_d["parent_probs"] = torch.zeros((2, 8, 48), dtype=torch.float32)
        step_exec.compute_batch_loss(
            inputs=inp_d,
            slots=sl_d,
            mask=mk_d,
            hold_slots=None,
            teacher_probs=None,
            teacher_mask=None,
            flags=flags_dyn,
            callables=callables,
            buffers=bufs,
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            self_cond_rng=random.Random(0),
            forward_and_loss_holder=[None],
            training=True,
            mark_dynamic_inputs=True,
            dynamic_dims=(0,),
        )
        assert mark_spy.call_count > 0
        assert all(c.args[1] == (0,) for c in mark_spy.call_args_list)


def test_compiled_rdrop_tail_and_head_submodules_fullgraph_parity() -> None:
    """Verify real torch.compile(backend='eager', fullgraph=True) fwd+bwd parity."""
    torch.manual_seed(0)
    exp = _make_axial_exp(model_arch="stage1_axial_2d", rdrop_kl_weight=0.25)
    mdl = model_builder.build_model(exp, feature_dim=16).eval()
    crit = models.ItgptPlacementLoss()
    bufs = loss_step.build_criterion_buffers(crit, mdl)
    callables = loss_step.build_step_callables(
        mdl,
        crit,
        loss_step.compute_loss_flags(exp),
        target_device=torch.device("cpu"),
        eval_model=mdl,
        forward_logits_fn=mdl.forward_logits,
        forward_aux_fn=mdl.forward_with_aux,
        forward_hold_fn=None,
        buffers=bufs,
    )
    torch._dynamo.reset()
    try:
        # _rdrop_step_tail parity.
        c_rdrop = torch.compile(
            callables.rdrop_tail_fn, backend="eager", dynamic=None, fullgraph=True
        )
        l1_e = torch.randn(2, 8, 48, requires_grad=True)
        l2_e = torch.randn(2, 8, 48, requires_grad=True)
        l1_c = l1_e.detach().clone().requires_grad_(True)
        l2_c = l2_e.detach().clone().requires_grad_(True)
        mk = torch.ones(2, 8)
        r_e = callables.rdrop_tail_fn(
            l1_e, l2_e, l1_e.square().mean(), l2_e.square().mean(), mk
        )
        r_c = c_rdrop(l1_c, l2_c, l1_c.square().mean(), l2_c.square().mean(), mk)
        torch.testing.assert_close(r_c, r_e, atol=1e-5, rtol=1e-5)
        r_e.backward()
        r_c.backward()
        assert l1_e.grad is not None and l1_c.grad is not None
        assert l2_e.grad is not None and l2_c.grad is not None
        torch.testing.assert_close(l1_c.grad, l1_e.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(l2_c.grad, l2_e.grad, atol=1e-5, rtol=1e-5)

        # early_bpm_film, conv_head, beat_aux parity.
        assert mdl.beat_aux is not None
        film_x = torch.randn(2, 8 * 48, 16, requires_grad=True)
        film_c_in = torch.randn(2, 64, requires_grad=True)
        film_m = torch.ones(2, 8 * 48, 1)
        bm = torch.ones(2, 8, dtype=torch.bool)
        gh = torch.randn(2, 8, 16, requires_grad=True)
        for mod, args in (
            (mdl.early_bpm_film, (film_x, film_c_in, film_m)),
            (mdl.conv_head, (gh, bm)),
            (mdl.beat_aux, (gh,)),
        ):
            c_mod = torch.compile(mod, backend="eager", dynamic=None, fullgraph=True)
            out_e = mod(*args)
            out_c = c_mod(*args)
            e_t = out_e[0] if isinstance(out_e, tuple) else out_e
            c_t = out_c[0] if isinstance(out_c, tuple) else out_c
            torch.testing.assert_close(c_t, e_t, atol=1e-5, rtol=1e-5)
            mod.zero_grad(set_to_none=True)
            e_t.square().mean().backward()
            g_e = [p.grad.clone() for p in mod.parameters() if p.grad is not None]
            mod.zero_grad(set_to_none=True)
            c_t.square().mean().backward()
            g_c = [p.grad.clone() for p in mod.parameters() if p.grad is not None]
            assert len(g_c) == len(g_e)
            for ge, gc in zip(g_e, g_c, strict=True):
                torch.testing.assert_close(gc, ge, atol=1e-5, rtol=1e-5)
    finally:
        torch._dynamo.reset()


def test_mark_dynamic_dims_skips_already_marked_indices() -> None:
    """mark_dynamic_dims skips dims already recorded in _dynamo_weak_dynamic_indices."""
    t = torch.zeros(4, 16)
    t._dynamo_weak_dynamic_indices = {0}  # type: ignore[attr-defined]
    with mock.patch.object(
        torch._dynamo, "maybe_mark_dynamic", autospec=True
    ) as mark_mock:
        runtime.mark_dynamic_dims(t, (0, 1))
    assert [c.args for c in mark_mock.call_args_list] == [(t, 1)]


def test_compile_placement_blocks_heads_pool_and_rdrop_tail() -> None:
    """compile_placement_blocks compiles early_bpm_film, beat_aux, conv_head, pool_and_onset, and rdrop."""
    exp_ax = _make_axial_exp(model_arch="stage1_axial_2d")
    mdl_ax = model_builder.build_model(exp_ax, feature_dim=16)
    compiled_mods: list[str] = []
    compiled_fns: list[object] = []

    def _spy_mod_compile(self_mod: torch.nn.Module, *a: object, **kw: object) -> Any:
        compiled_mods.append(type(self_mod).__name__)
        return self_mod

    def _spy_fn_compile(fn: object, *a: object, **kw: object) -> object:
        compiled_fns.append(fn)
        return fn

    with (
        mock.patch(
            "torch.nn.Module.compile", side_effect=_spy_mod_compile, autospec=True
        ),
        mock.patch("torch.compile", side_effect=_spy_fn_compile, autospec=True),
    ):
        model_builder.compile_placement_blocks(mdl_ax)
    assert mdl_ax._compiled_pool_and_onset is not None
    assert "ZeroInitFiLM" in compiled_mods
    assert "ItgptBeatAuxHead" in compiled_mods
    # conv_head is fused inside _compiled_pool_and_onset, never double-compiled separately.
    assert "MaskedConvHead" not in compiled_mods
    n_fns = len(compiled_fns)
    with (
        mock.patch(
            "torch.nn.Module.compile", side_effect=_spy_mod_compile, autospec=True
        ),
        mock.patch("torch.compile", side_effect=_spy_fn_compile, autospec=True),
    ):
        model_builder.compile_placement_blocks(mdl_ax)
    assert len(compiled_fns) == n_fns

    # Conformer compiles conv_head and beat_aux directly.
    exp_cf = _make_axial_exp(model_arch="conformer")
    mdl_cf = model_builder.build_model(exp_cf, feature_dim=16)
    compiled_mods.clear()
    with (
        mock.patch(
            "torch.nn.Module.compile", side_effect=_spy_mod_compile, autospec=True
        ),
        mock.patch("torch.compile", side_effect=_spy_fn_compile, autospec=True),
    ):
        model_builder.compile_placement_blocks(mdl_cf)
    assert "MaskedConvHead" in compiled_mods
    assert "ItgptBeatAuxHead" in compiled_mods

    # CUDA loss_step compiles rdrop_tail_fn only when rdrop_kl_weight > 0.
    crit = models.ItgptPlacementLoss()
    bufs = loss_step.build_criterion_buffers(crit, mdl_ax)
    compiled_loss_names: list[str] = []

    def _spy_loss_compile(fn: Any, *a: object, **kw: object) -> Any:
        compiled_loss_names.append(getattr(fn, "__name__", ""))
        return fn

    with mock.patch("torch.compile", side_effect=_spy_loss_compile, autospec=True):
        loss_step.build_step_callables(
            mdl_ax,
            crit,
            loss_step.compute_loss_flags(_make_axial_exp(rdrop_kl_weight=0.0)),
            target_device=torch.device("cuda", 0),
            eval_model=mdl_ax,
            forward_logits_fn=mdl_ax.forward_logits,
            forward_aux_fn=mdl_ax.forward_with_aux,
            forward_hold_fn=None,
            buffers=bufs,
            compile_cuda_loss=True,
        )
    assert compiled_loss_names == ["_loss_from_outputs"]
    compiled_loss_names.clear()
    with mock.patch("torch.compile", side_effect=_spy_loss_compile, autospec=True):
        loss_step.build_step_callables(
            mdl_ax,
            crit,
            loss_step.compute_loss_flags(_make_axial_exp(rdrop_kl_weight=0.5)),
            target_device=torch.device("cuda", 0),
            eval_model=mdl_ax,
            forward_logits_fn=mdl_ax.forward_logits,
            forward_aux_fn=mdl_ax.forward_with_aux,
            forward_hold_fn=None,
            buffers=bufs,
            compile_cuda_loss=True,
        )
    assert compiled_loss_names == ["_loss_from_outputs", "_rdrop_step_tail"]


def test_axial2d_compiled_pool_and_onset_parity_and_mark_dynamic_dedup() -> None:
    """Verify exact forward/backward parity and reduced mark_dynamic_dims calls on Axial2D."""
    torch.manual_seed(0)
    exp = _make_axial_exp(model_arch="stage1_axial_2d")
    mdl_eager = model_builder.build_model(exp, feature_dim=16)
    mdl_comp = model_builder.build_model(exp, feature_dim=16)
    mdl_comp.load_state_dict(mdl_eager.state_dict())
    mdl_eager.eval()
    mdl_comp.eval()

    # Compile pool_and_onset + block sub-beat targets with eager backend (no graph breaks).
    torch._dynamo.reset()
    try:
        mdl_comp._compiled_pool_and_onset = torch.compile(
            mdl_comp._forward_pool_and_onset_impl,
            backend="eager",
            dynamic=None,
            fullgraph=True,
        )
        for blk in mdl_comp.blocks:
            assert isinstance(blk, axial2d.Axial2DBlock)
            blk._compiled_subbeat_axial_and_pool = torch.compile(
                blk._forward_subbeat_axial_and_pool,
                backend="eager",
                dynamic=None,
                fullgraph=True,
            )
            blk._compiled_subbeat_bcast = torch.compile(
                blk._forward_subbeat_bcast,
                backend="eager",
                dynamic=None,
                fullgraph=True,
            )

        for seq_len in (8, 12):
            inputs = {
                "audio": torch.randn(2, seq_len, 48, 16),
                "bpm": torch.tensor([[120.0], [140.0]]),
                "difficulty": torch.tensor([[2.0], [3.0]]),
                "beat_mask": torch.ones(2, seq_len),
            }
            mdl_eager.zero_grad(set_to_none=True)
            mdl_comp.zero_grad(set_to_none=True)
            out_e, aux_e = mdl_eager.forward_with_aux(inputs)
            out_c, aux_c = mdl_comp.forward_with_aux(inputs)
            torch.testing.assert_close(out_c, out_e, atol=1e-5, rtol=1e-5)
            assert aux_e is not None and aux_c is not None
            for key in aux_e:
                torch.testing.assert_close(aux_c[key], aux_e[key], atol=1e-5, rtol=1e-5)
            out_e.square().mean().backward()
            out_c.square().mean().backward()
            for (name_e, p_e), (_, p_c) in zip(
                mdl_eager.named_parameters(), mdl_comp.named_parameters(), strict=True
            ):
                if p_e.grad is None:
                    assert p_c.grad is None, name_e
                else:
                    assert p_c.grad is not None, name_e
                    torch.testing.assert_close(p_c.grad, p_e.grad, atol=1e-5, rtol=1e-5)

        # Standalone Axial2DBlock(mark_dynamic=True) marks all 10 block-local tensors
        # (+ 3 inter-beat DeltaNet marks = 13); mark_dynamic=False skips only the 7
        # loop-invariant marks while keeping fresh h_2d marked before _compiled_subbeat_bcast.
        blk0 = mdl_comp.blocks[0]
        assert isinstance(blk0, axial2d.Axial2DBlock)
        seen_bcast_dyn_dims: list[set[int] | None] = []
        orig_bcast = blk0._compiled_subbeat_bcast
        assert orig_bcast is not None

        def _spy_bcast(
            h_in: torch.Tensor, hb_in: torch.Tensor, m_in: torch.Tensor
        ) -> torch.Tensor:
            seen_bcast_dyn_dims.append(
                set(getattr(h_in, "_dynamo_weak_dynamic_indices", ()))
            )
            return orig_bcast(h_in, hb_in, m_in)

        blk0._compiled_subbeat_bcast = _spy_bcast
        bm = torch.ones(2, 8, dtype=torch.bool)
        with mock.patch.object(
            axial2d.common, "mark_dynamic_dims", autospec=True
        ) as mark_spy:
            blk0(
                torch.randn(2, 8, 48, 16),
                torch.randn(2, 64),
                beat_mask=bm,
                beat_attn_mask=torch.ones(2, 1, 8, 8, dtype=torch.bool),
                win_attn_mask=torch.zeros(16, 1, 1, 144),
                mark_dynamic=True,
            )
        calls_dynamic_true = mark_spy.call_count
        with mock.patch.object(
            axial2d.common, "mark_dynamic_dims", autospec=True
        ) as mark_spy:
            blk0(
                torch.randn(2, 8, 48, 16),
                torch.randn(2, 64),
                beat_mask=bm,
                beat_attn_mask=torch.ones(2, 1, 8, 8, dtype=torch.bool),
                win_attn_mask=torch.zeros(16, 1, 1, 144),
                mark_dynamic=False,
            )
        calls_dynamic_false = mark_spy.call_count
        assert calls_dynamic_true - calls_dynamic_false == 7

        # Real mark_dynamic_dims marks fresh h_2d with {0, 1} before _compiled_subbeat_bcast.
        seen_bcast_dyn_dims.clear()
        blk0(
            torch.randn(2, 8, 48, 16),
            torch.randn(2, 64),
            beat_mask=bm,
            beat_attn_mask=torch.ones(2, 1, 8, 8, dtype=torch.bool),
            win_attn_mask=torch.zeros(16, 1, 1, 144),
            mark_dynamic=False,
        )
        assert seen_bcast_dyn_dims == [{0, 1}]
    finally:
        torch._dynamo.reset()
