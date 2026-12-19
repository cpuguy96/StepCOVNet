import pytest
import torch

from stepcovnet.stage2.evaluation import hold_lookahead_runner_pool as pool


def test_sync_gc_empty_cache_skips_safely_on_cpu_only_torch_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    pool._sync_gc_empty_cache(torch.device("cuda:0"))
    assert calls == []


def test_sync_gc_empty_cache_propagates_real_cuda_runtime_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _boom_sync(_d: object = None) -> None:
        raise RuntimeError("cuda sync fault")

    monkeypatch.setattr(torch.cuda, "synchronize", _boom_sync)
    with pytest.raises(RuntimeError, match="cuda sync fault"):
        pool._sync_gc_empty_cache(torch.device("cuda:0"))

    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)

    def _boom_empty() -> None:
        raise RuntimeError("cuda empty_cache fault")

    monkeypatch.setattr(torch.cuda, "empty_cache", _boom_empty)
    with pytest.raises(RuntimeError, match="cuda empty_cache fault"):
        pool._sync_gc_empty_cache(torch.device("cuda:0"))
