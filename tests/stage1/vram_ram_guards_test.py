from __future__ import annotations

import pathlib
from types import SimpleNamespace
from unittest import mock

import torch

from stepcovnet.runtime import perf as perf_mod
from stepcovnet.stage1.trainers import cuda_prefetch
from tools.ci import audit_train_log_perf

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_wsl_gpu_env_enables_cuda_expandable_segments() -> None:
    """Keep CUDA expandable_segments enabled in WSL env to prevent WDDM spillover."""
    env_script = (_REPO_ROOT / "scripts" / "wsl_gpu_env.sh").read_text(encoding="utf-8")
    assert "PYTORCH_CUDA_ALLOC_CONF" in env_script
    assert "expandable_segments:True" in env_script


def test_cuda_async_prefetch_requires_12gib_for_wide_ssl() -> None:
    """Block GPU double-buffering of ~480 MiB Tri-SSL batches on <=10.5 GiB GPUs."""
    dev = torch.device("cuda", 0)
    with mock.patch.object(
        torch.cuda, "is_available", return_value=True, autospec=True
    ):
        with mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(total_memory=8 * 1024**3),
            autospec=True,
        ):
            assert not cuda_prefetch.should_use_cuda_async_prefetch(
                dev, feature_dim=2560
            )
            assert cuda_prefetch.should_use_cuda_async_prefetch(dev, feature_dim=768)

        with mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(total_memory=24 * 1024**3),
            autospec=True,
        ):
            assert cuda_prefetch.should_use_cuda_async_prefetch(dev, feature_dim=2560)


def test_collect_epoch_perf_warnings_catches_host_ram_and_gpu_spike() -> None:
    """Warn automatically on >=85% host RSS and >2x mid-run CUDA GPU spikes."""
    seen: set[str] = set()
    msgs = perf_mod.collect_epoch_perf_warnings(
        epoch_num=4,
        device=torch.device("cuda", 0),
        data_s=1.0,
        gpu_s=560.0,
        val_s=20.0,
        steps_per_epoch=1000,
        amp_dtype=torch.float16,
        compiled=True,
        warned_flags=seen,
        steady_epoch=3,
        peak_vram_gib=7.7,
        total_vram_gib=8.0,
        host_rss_gib=13.2,
        host_total_ram_gib=15.0,
        prior_min_steady_gpu_s=120.0,
    )
    joined = "\n".join(msgs)
    assert "WDDM/VRAM spillover risk" in joined
    assert "OOM SIGKILL risk" in joined
    assert "CUDA GPU time spiked 560.0s vs prior steady min 120.0s" in joined


def test_audit_train_log_perf_catches_single_epoch_wddm_spike(
    tmp_path: pathlib.Path,
) -> None:
    """Fail strict audit when one steady epoch spikes >2x even if median stays low."""
    log_path = tmp_path / "train.log"
    log_path.write_text(
        "\n".join(
            [
                "[perf-meta] stage=itgpt device=cuda amp=fp16 compile=true batch_size=2 steps_per_epoch=500 params=11000000",
                "[ep 001/005] loss=2.0 val_loss=0.2 lr=1e-4 (90.00s data=1.00s gpu=85.00s val=4.00s)",
                "[ep 002/005] loss=1.5 val_loss=0.15 lr=2e-4 (58.00s data=1.00s gpu=52.00s val=5.00s)",
                "[ep 003/005] loss=1.3 val_loss=0.13 lr=2e-4 (58.00s data=1.00s gpu=53.00s val=4.00s)",
                "[ep 004/005] loss=1.2 val_loss=0.12 lr=2e-4 (260.00s data=1.00s gpu=245.00s val=14.00s)",
                "[ep 005/005] loss=1.1 val_loss=0.11 lr=2e-4 (58.00s data=1.00s gpu=54.00s val=3.00s)",
            ]
        ),
        encoding="utf-8",
    )
    report = audit_train_log_perf.audit_train_log_perf(log_path)
    assert report["status"] == "WARN"
    assert any(r.startswith("gpu_spike(") for r in report["reasons"])
