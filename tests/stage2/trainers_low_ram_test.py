from __future__ import annotations

import contextlib
import pathlib
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, trainers
from stepcovnet.stage2.datasets import chart as chart_mod


def _tiny_chart(n_steps: int = 8) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="final_data/t",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.arange(n_steps, dtype=np.float64) * 0.5,
        beats=np.arange(n_steps, dtype=np.float64),
        arrow_codes=np.array([1, 4, 16, 64] * (n_steps // 4), dtype=np.int64),
        delta_beat_prev=np.full(n_steps, 0.5, dtype=np.float32),
        delta_beat_next=np.full(n_steps, 0.5, dtype=np.float32),
        beat_phase=np.zeros(n_steps, dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def test_trainers_disables_pin_memory_on_low_ram_cuda_host(
    tmp_path: pathlib.Path,
) -> None:
    """<= 18 GiB CUDA hosts must keep pin_memory=False to avoid WSL2 slab OOMs."""
    ch = _tiny_chart(8)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        batch_size=2,
        context_len=4,
        mirror_augment=False,
    )
    mdl_cfg = config.SelectionModelConfig(
        model_type=constants.MODEL_TYPE_K4_ITGPT,
        d_model=16,
        n_heads=2,
        n_audio_layers=0,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=1,
    )

    class _FakeCudaDev:
        type = "cuda"

        def __str__(self) -> str:
            return "cuda:0"

    def _run_with_host_ram(ram_bytes: int | None) -> tuple[int, int]:
        run_exp = config.SelectionExperimentConfig(
            dataset=ds_cfg,
            model=mdl_cfg,
            run=config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=1,
                eval_every_epochs=1,
                mixed_precision=False,
                use_ema=False,
                model_output_dir=str(tmp_path / f"run_{ram_bytes}"),
            ),
        )
        pin_calls = 0
        orig_zeros: Any = torch.zeros
        orig_to: Any = torch.Tensor.to
        orig_mod_to: Any = torch.nn.Module.to

        def _spy_pin(self_t: torch.Tensor) -> torch.Tensor:
            nonlocal pin_calls
            pin_calls += 1
            return self_t

        def _cpu_zeros(*args: Any, **kwargs: Any) -> torch.Tensor:
            if isinstance(kwargs.get("device"), _FakeCudaDev):
                kwargs = dict(kwargs, device=torch.device("cpu"))
            return orig_zeros(*args, **kwargs)

        def _cpu_to(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            if args and isinstance(args[0], _FakeCudaDev):
                args = (torch.device("cpu"), *args[1:])
            if isinstance(kwargs.get("device"), _FakeCudaDev):
                kwargs = dict(kwargs, device=torch.device("cpu"))
            return orig_to(self_t, *args, **kwargs)

        def _cpu_mod_to(
            self_m: torch.nn.Module, *args: Any, **kwargs: Any
        ) -> torch.nn.Module:
            if args and isinstance(args[0], _FakeCudaDev):
                args = (torch.device("cpu"), *args[1:])
            if isinstance(kwargs.get("device"), _FakeCudaDev):
                kwargs = dict(kwargs, device=torch.device("cpu"))
            return orig_mod_to(self_m, *args, **kwargs)

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(
                    datasets,
                    "load_selection_split",
                    side_effect=[[ch], []],
                    autospec=True,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    trainers.runtime,
                    "resolve_device",
                    return_value=_FakeCudaDev(),
                    autospec=True,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    trainers.runtime,
                    "configure_cuda_performance",
                    autospec=True,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    trainers.runtime,
                    "resolve_amp_dtype",
                    return_value=None,
                    autospec=True,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    trainers.runtime,
                    "autocast_context",
                    side_effect=lambda *_a, **_kw: torch.enable_grad(),
                    autospec=True,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    chart_mod,
                    "host_mem_total_bytes",
                    return_value=ram_bytes,
                    autospec=True,
                )
            )
            spy_gc = stack.enter_context(
                mock.patch.object(
                    trainers.aux_disk_cache.gc,
                    "collect",
                    wraps=trainers.aux_disk_cache.gc.collect,
                    autospec=True,
                )
            )
            stack.enter_context(
                mock.patch.object(torch.Tensor, "pin_memory", new=_spy_pin)
            )
            stack.enter_context(mock.patch.object(torch, "zeros", new=_cpu_zeros))
            stack.enter_context(mock.patch.object(torch.Tensor, "to", new=_cpu_to))
            stack.enter_context(
                mock.patch.object(torch.nn.Module, "to", new=_cpu_mod_to)
            )
            assert (
                trainers.train_selection(run_exp, device="cuda", precision="fp32")[
                    "epochs_completed"
                ]
                == 1
            )
            gc_calls = spy_gc.call_count
        return pin_calls, gc_calls

    for ram_val, expect_pin in (
        (None, True),
        (0, True),
        (-1, True),
        (16 * 1024**3, False),
        (18 * 1024**3, False),
        (18 * 1024**3 + 1, True),
        (32 * 1024**3, True),
    ):
        pins, gc_n = _run_with_host_ram(ram_val)
        assert (pins > 0) is expect_pin, f"ram={ram_val} pins={pins}"
        assert gc_n >= 1, f"expected per-epoch _malloc_trim() GC for ram={ram_val}"
