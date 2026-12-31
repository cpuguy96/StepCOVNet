from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import config, datasets, trainers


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


def test_prewarm_deltanet_fla_for_compile_deduplicates_head_dims(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Pre-warming registers FLA custom ops per unique DeltaNet head_dim safely."""
    from stepcovnet.nn import deltanet
    from stepcovnet.stage2 import trainers_setup

    calls: list[tuple[torch.device, int, torch.dtype | None, bool]] = []

    def _fake_can_compile(
        device: torch.device,
        head_dim: int,
        *,
        amp_dtype: torch.dtype | None = None,
        auto_resolve_amp: bool = True,
    ) -> bool:
        calls.append((device, head_dim, amp_dtype, auto_resolve_amp))
        return head_dim == 32

    monkeypatch.setattr(
        deltanet, "can_compile_bidelta_block_with_fla", _fake_can_compile
    )

    m32_a = deltanet.ChunkedGatedDeltaNet(d_model=128, n_heads=4, chunk_size=16)
    m32_b = deltanet.ChunkedGatedDeltaNet(d_model=128, n_heads=4, chunk_size=16)
    m16 = deltanet.ChunkedGatedDeltaNet(d_model=128, n_heads=8, chunk_size=16)
    model = torch.nn.Sequential(m32_a, m32_b, m16)

    # Non-CUDA devices (cpu, mps) return 0 without probing.
    for non_cuda in (torch.device("cpu"), torch.device("mps")):
        assert (
            trainers_setup.prewarm_deltanet_fla_for_compile(
                model, non_cuda, amp_dtype=torch.bfloat16
            )
            == 0
        )
    assert calls == []

    # Model without DeltaNet returns 0 on CUDA without probing.
    cuda_dev = torch.device("cuda:0")
    assert (
        trainers_setup.prewarm_deltanet_fla_for_compile(
            torch.nn.Linear(4, 4), cuda_dev, amp_dtype=torch.bfloat16
        )
        == 0
    )
    assert calls == []

    # Resolved fp32 (amp_dtype=None or torch.float32) skips Triton probe and guards WY.
    for fp32_dtype in (None, torch.float32):
        for mod in (m32_a, m32_b, m16):
            mod._disable_compiled_wy_fallback = False
        assert (
            trainers_setup.prewarm_deltanet_fla_for_compile(
                model, cuda_dev, amp_dtype=fp32_dtype
            )
            == 0
        )
        assert m32_a._disable_compiled_wy_fallback is True
        assert m32_b._disable_compiled_wy_fallback is True
        assert m16._disable_compiled_wy_fallback is True
    assert calls == []

    # CUDA bf16 probes sorted unique head_dims (16, 32) once each and clears guard
    # on warmed modules (head_dim=32) while keeping WY guarded on un-warmed (16).
    warmed = trainers_setup.prewarm_deltanet_fla_for_compile(
        model, cuda_dev, amp_dtype=torch.bfloat16
    )
    assert warmed == 1
    assert calls == [
        (cuda_dev, 16, torch.bfloat16, False),
        (cuda_dev, 32, torch.bfloat16, False),
    ]
    assert m32_a._disable_compiled_wy_fallback is False
    assert m32_b._disable_compiled_wy_fallback is False
    assert m16._disable_compiled_wy_fallback is True

    # Explicit fp16 also probes cleanly.
    calls.clear()
    assert (
        trainers_setup.prewarm_deltanet_fla_for_compile(
            model, cuda_dev, amp_dtype=torch.float16
        )
        == 1
    )
    assert calls == [
        (cuda_dev, 16, torch.float16, False),
        (cuda_dev, 32, torch.float16, False),
    ]

    # auto_resolve_amp=True with amp_dtype=None resolves via runtime.resolve_amp_dtype.
    from stepcovnet import runtime

    calls.clear()
    monkeypatch.setattr(runtime, "resolve_amp_dtype", lambda _p, _d: torch.bfloat16)
    assert (
        trainers_setup.prewarm_deltanet_fla_for_compile(
            model, cuda_dev, amp_dtype=None, auto_resolve_amp=True
        )
        == 1
    )
    assert calls == [
        (cuda_dev, 16, torch.bfloat16, False),
        (cuda_dev, 32, torch.bfloat16, False),
    ]

    # Mixed head_dims where an earlier head_dim (16) succeeds and a later head_dim (32)
    # disables FLA globally (either via probe fallback or non-fallback exception) must
    # clear warmed_dims, guard ALL modules, break immediately, and return 0.
    prev_fla_disabled = deltanet._FLA_RUNTIME_DISABLED
    try:
        # Case A: later head_dim raises a non-fallback exception after head_dim=16 warmed.
        deltanet._FLA_RUNTIME_DISABLED = False
        probed_dims: list[int] = []

        def _fail_on_32(
            _dev: torch.device,
            head_dim: int,
            *,
            amp_dtype: torch.dtype | None = None,
            auto_resolve_amp: bool = True,
        ) -> bool:
            del amp_dtype, auto_resolve_amp
            probed_dims.append(head_dim)
            if head_dim == 16:
                return True
            raise OSError("broken triton ptxas")

        monkeypatch.setattr(deltanet, "can_compile_bidelta_block_with_fla", _fail_on_32)
        m64 = deltanet.ChunkedGatedDeltaNet(d_model=128, n_heads=2, chunk_size=16)
        mixed_model = torch.nn.Sequential(m32_a, m32_b, m16, m64)
        for mod in (m32_a, m32_b, m16, m64):
            mod._disable_compiled_wy_fallback = False
        assert (
            trainers_setup.prewarm_deltanet_fla_for_compile(
                mixed_model, cuda_dev, amp_dtype=torch.bfloat16
            )
            == 0
        )
        assert probed_dims == [16, 32]
        assert deltanet._FLA_RUNTIME_DISABLED is True
        assert all(
            mod._disable_compiled_wy_fallback for mod in (m32_a, m32_b, m16, m64)
        )
        warn_out = capsys.readouterr().out
        assert warn_out.count("DeltaNet FLA prewarm failed") == 1
        assert "head_dim=32" in warn_out
        assert "broken triton ptxas" in warn_out

        # Case B: later head_dim returns False after flipping _FLA_RUNTIME_DISABLED=True.
        deltanet._FLA_RUNTIME_DISABLED = False
        probed_dims.clear()

        def _disable_on_32(
            _dev: torch.device,
            head_dim: int,
            *,
            amp_dtype: torch.dtype | None = None,
            auto_resolve_amp: bool = True,
        ) -> bool:
            del amp_dtype, auto_resolve_amp
            probed_dims.append(head_dim)
            if head_dim == 16:
                return True
            deltanet._FLA_RUNTIME_DISABLED = True
            return False

        monkeypatch.setattr(
            deltanet, "can_compile_bidelta_block_with_fla", _disable_on_32
        )
        for mod in (m32_a, m32_b, m16, m64):
            mod._disable_compiled_wy_fallback = False
        assert (
            trainers_setup.prewarm_deltanet_fla_for_compile(
                mixed_model, cuda_dev, amp_dtype=torch.bfloat16
            )
            == 0
        )
        assert probed_dims == [16, 32]
        assert all(
            mod._disable_compiled_wy_fallback for mod in (m32_a, m32_b, m16, m64)
        )
    finally:
        deltanet._FLA_RUNTIME_DISABLED = prev_fla_disabled


def test_train_selection_prewarms_deltanet_before_compile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """train_selection calls prewarm_deltanet_fla_for_compile strictly before compile."""
    from stepcovnet import runtime

    events: list[tuple[str, object]] = []
    prewarm_return = [1]

    class _StopAfterCompile(BaseException):
        pass

    def _fake_prewarm(
        _model: torch.nn.Module,
        dev: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
        auto_resolve_amp: bool = False,
    ) -> int:
        del auto_resolve_amp
        events.append(("prewarm", (dev.type, amp_dtype)))
        return prewarm_return[0]

    def _fake_cppw(
        dev: torch.device,
        *,
        compile_mode: str | None = None,
        inductor_config: object = None,
    ) -> tuple[bool, bool | None]:
        del inductor_config
        events.append(("cpp_wrapper", (dev.type, compile_mode)))
        return True, False

    def _fake_restore(
        prev_val: bool | None,
        *,
        inductor_config: object = None,
    ) -> None:
        del inductor_config
        events.append(("restore_cppw", prev_val))

    def _fake_compile(
        model: torch.nn.Module,
        dev: torch.device,
        *,
        enable: bool = False,
        mode: str | None = None,
        dynamic: bool | None = None,
    ) -> torch.nn.Module:
        del model, dev, dynamic
        events.append(("compile", (enable, mode)))
        raise _StopAfterCompile("verified ordering")

    dummy_chart = _tiny_chart(8)
    monkeypatch.setattr(
        trainers.datasets, "load_selection_split", lambda *_a, **_kw: [dummy_chart]
    )
    monkeypatch.setattr(
        trainers.datasets,
        "chart_sampling_weights",
        lambda charts: np.ones(len(charts), dtype=np.float64),
    )
    monkeypatch.setattr(
        trainers.datasets, "precompute_selection_aux", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        trainers.models,
        "build_selection_model",
        lambda _exp: torch.nn.Linear(4, 4),
    )
    monkeypatch.setattr(trainers, "prewarm_deltanet_fla_for_compile", _fake_prewarm)
    monkeypatch.setattr(trainers, "configure_cuda_cpp_wrapper_for_compile", _fake_cppw)
    monkeypatch.setattr(trainers, "restore_inductor_cpp_wrapper", _fake_restore)
    monkeypatch.setattr(runtime, "compile_for_device", _fake_compile)
    monkeypatch.setattr(runtime, "resolve_amp_dtype", lambda _p, _d: torch.bfloat16)

    def _make_exp(
        name: str, *, compile_flag: bool, mode: str | None
    ) -> config.SelectionExperimentConfig:
        return config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="dummy.json"),
            model=config.SelectionModelConfig(),
            run=config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=1,
                compile_model=compile_flag,
                compile_mode=mode,
                model_output_dir=str(tmp_path / name),
            ),
        )

    # CUDAGraph modes ("reduce-overhead", "max-autotune") downgrade when FLA is warmed,
    # then configure_cuda_cpp_wrapper_for_compile sees the downgraded mode before compile,
    # and restore_inductor_cpp_wrapper runs on exception exit.
    for req_mode, exp_mode in (
        ("reduce-overhead", "default"),
        ("max-autotune", "max-autotune-no-cudagraphs"),
    ):
        events.clear()
        with pytest.raises(_StopAfterCompile):
            trainers.train_selection(
                _make_exp(f"downgrade_{req_mode}", compile_flag=True, mode=req_mode),
                device="cpu",
                compile_model=False,
            )
        assert events == [
            ("prewarm", ("cpu", torch.bfloat16)),
            ("cpp_wrapper", ("cpu", exp_mode)),
            ("compile", (True, exp_mode)),
            ("restore_cppw", False),
        ]
        out_txt = capsys.readouterr().out
        assert "pre-warmed DeltaNet FLA custom op (1 head_dim group(s)" in out_txt
        assert f"downgrading compile_mode '{req_mode}' -> '{exp_mode}'" in out_txt
        assert (
            f"enabled TorchInductor cpp_wrapper for non-CUDAGraph CUDA compile (mode={exp_mode})"
            in out_txt
        )

    # Non-CUDAGraph modes (None, "default", "max-autotune-no-cudagraphs") stay intact,
    # including when compilation is enabled via CLI compile_model=True override.
    for req_mode, cfg_flag, cli_flag in (
        (None, True, False),
        ("default", True, False),
        ("max-autotune-no-cudagraphs", False, True),
    ):
        events.clear()
        with pytest.raises(_StopAfterCompile):
            trainers.train_selection(
                _make_exp(
                    f"keep_{req_mode}_{cli_flag}",
                    compile_flag=cfg_flag,
                    mode=req_mode,
                ),
                device="cpu",
                compile_model=cli_flag,
            )
        assert events == [
            ("prewarm", ("cpu", torch.bfloat16)),
            ("cpp_wrapper", ("cpu", req_mode)),
            ("compile", (True, req_mode)),
            ("restore_cppw", False),
        ]
        assert "downgrading compile_mode" not in capsys.readouterr().out

    # When prewarm returns 0 (non-DeltaNet or disabled FLA), CUDAGraph mode stays intact.
    events.clear()
    prewarm_return[0] = 0
    with pytest.raises(_StopAfterCompile):
        trainers.train_selection(
            _make_exp("no_fla_ro", compile_flag=True, mode="reduce-overhead"),
            device="cpu",
            compile_model=False,
        )
    assert events == [
        ("prewarm", ("cpu", torch.bfloat16)),
        ("cpp_wrapper", ("cpu", "reduce-overhead")),
        ("compile", (True, "reduce-overhead")),
        ("restore_cppw", False),
    ]
    assert "downgrading compile_mode" not in capsys.readouterr().out

    # When compile is disabled (even with compile_mode="reduce-overhead"), prewarm &
    # downgrade & cpp_wrapper are skipped cleanly.
    events.clear()
    prewarm_return[0] = 1
    with pytest.raises(_StopAfterCompile):
        trainers.train_selection(
            _make_exp("eager_ro", compile_flag=False, mode="reduce-overhead"),
            device="cpu",
            compile_model=False,
        )
    assert events == [
        ("compile", (False, "reduce-overhead")),
        ("restore_cppw", None),
    ]
    out_eager = capsys.readouterr().out
    assert "pre-warmed DeltaNet FLA" not in out_eager
    assert "downgrading compile_mode" not in out_eager

    # Failure in pre-loop setup (e.g. build_adamw_optimizer) still restores cpp_wrapper
    # via the outer finally block without leaking sticky Inductor state.
    events.clear()
    monkeypatch.setattr(
        runtime,
        "compile_for_device",
        lambda m, *_a, **_kw: m,
    )
    monkeypatch.setattr(
        trainers,
        "build_adamw_optimizer",
        lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterCompile("setup fail")),
    )
    with pytest.raises(_StopAfterCompile, match="setup fail"):
        trainers.train_selection(
            _make_exp("setup_fail", compile_flag=True, mode="default"),
            device="cpu",
            compile_model=False,
        )
    assert events == [
        ("prewarm", ("cpu", torch.bfloat16)),
        ("cpp_wrapper", ("cpu", "default")),
        ("restore_cppw", False),
    ]

    # RuntimeError during compile_for_device restores cpp_wrapper immediately,
    # clears prev_cpp_wrapper, and falls back to eager cleanly.
    events.clear()

    def _compile_boom(*_a: object, **_kw: object) -> torch.nn.Module:
        raise RuntimeError("inductor unsupported")

    monkeypatch.setattr(runtime, "compile_for_device", _compile_boom)
    with pytest.raises(_StopAfterCompile, match="setup fail"):
        trainers.train_selection(
            _make_exp("compile_fail", compile_flag=True, mode="default"),
            device="cpu",
            compile_model=False,
        )
    assert events == [
        ("prewarm", ("cpu", torch.bfloat16)),
        ("cpp_wrapper", ("cpu", "default")),
        ("restore_cppw", False),
        ("restore_cppw", None),
    ]
    assert "torch.compile failed" in capsys.readouterr().out


def test_configure_cuda_cpp_wrapper_for_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cpp_wrapper activates only for non-CUDAGraph Linux CUDA with a usable C++ compiler."""
    import shutil
    import sys

    from stepcovnet.stage2 import trainers_setup

    cuda_dev = torch.device("cuda:0")
    cpu_dev = torch.device("cpu")

    class _FakeInductorCfg:
        def __init__(self, initial: bool = False) -> None:
            self.cpp_wrapper = initial

    monkeypatch.delenv("TORCHINDUCTOR_CPP_WRAPPER", raising=False)
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/g++" if name == "g++" else None
    )

    # Non-CUDA and non-Linux skip cleanly without mutating config.
    cfg = _FakeInductorCfg(initial=False)
    assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
        cpu_dev, compile_mode="default", inductor_config=cfg
    ) == (False, None)
    assert cfg.cpp_wrapper is False

    monkeypatch.setattr(sys, "platform", "win32")
    assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
        cuda_dev, compile_mode="default", inductor_config=cfg
    ) == (False, None)
    monkeypatch.setattr(sys, "platform", "linux")

    # CUDAGraph modes reset sticky cpp_wrapper=True back to False and return prior value.
    for cg_mode in ("reduce-overhead", "max-autotune", " REDUCE-OVERHEAD "):
        cfg = _FakeInductorCfg(initial=True)
        assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
            cuda_dev, compile_mode=cg_mode, inductor_config=cfg
        ) == (False, True)
        assert cfg.cpp_wrapper is False
        trainers_setup.restore_inductor_cpp_wrapper(True, inductor_config=cfg)
        assert cfg.cpp_wrapper is True

    # Explicit env opt-out resets sticky cpp_wrapper=True back to False.
    for off_val in ("0", "false", "NO", "off"):
        monkeypatch.setenv("TORCHINDUCTOR_CPP_WRAPPER", off_val)
        cfg = _FakeInductorCfg(initial=True)
        assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
            cuda_dev, compile_mode="default", inductor_config=cfg
        ) == (False, True)
        assert cfg.cpp_wrapper is False
    monkeypatch.delenv("TORCHINDUCTOR_CPP_WRAPPER", raising=False)

    # CXX with compiler flags ("g++ -O2") or wrapper ("ccache g++") succeeds via shlex.
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in ("g++", "ccache") else None,
    )
    for cxx_val in ("g++ -O2", "ccache g++"):
        monkeypatch.setenv("CXX", cxx_val)
        cfg = _FakeInductorCfg(initial=False)
        assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
            cuda_dev, compile_mode="default", inductor_config=cfg
        ) == (True, False)
        assert cfg.cpp_wrapper is True

    # Explicit invalid or unquoted CXX returns False even when g++ is on PATH.
    for bad_cxx in ("/nonexistent/clang++", '"unterminated'):
        monkeypatch.setenv("CXX", bad_cxx)
        cfg = _FakeInductorCfg(initial=False)
        assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
            cuda_dev, compile_mode="default", inductor_config=cfg
        ) == (False, None)
        assert cfg.cpp_wrapper is False
    monkeypatch.delenv("CXX", raising=False)

    # Missing compiler when CXX is unset skips cleanly when already False,
    # and resets sticky cpp_wrapper=True back to False.
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    cfg = _FakeInductorCfg(initial=False)
    assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
        cuda_dev, compile_mode="default", inductor_config=cfg
    ) == (False, None)
    assert cfg.cpp_wrapper is False
    cfg_sticky = _FakeInductorCfg(initial=True)
    assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
        cuda_dev, compile_mode="default", inductor_config=cfg_sticky
    ) == (False, True)
    assert cfg_sticky.cpp_wrapper is False

    # Missing cpp_wrapper attribute on inductor_config returns (False, None) cleanly;
    # restore handles None, missing attribute, and setter exceptions cleanly.
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/g++" if name == "g++" else None
    )
    assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
        cuda_dev, compile_mode="default", inductor_config=object()
    ) == (False, None)
    trainers_setup.restore_inductor_cpp_wrapper(None, inductor_config=object())
    trainers_setup.restore_inductor_cpp_wrapper(True, inductor_config=object())

    class _ReadOnlyInductorCfg:
        @property
        def cpp_wrapper(self) -> bool:
            return False

        @cpp_wrapper.setter
        def cpp_wrapper(self, _value: bool) -> None:
            raise RuntimeError("frozen inductor config")

    ro_cfg = _ReadOnlyInductorCfg()
    assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
        cuda_dev, compile_mode="default", inductor_config=ro_cfg
    ) == (False, None)
    trainers_setup.restore_inductor_cpp_wrapper(True, inductor_config=ro_cfg)

    # Valid non-CUDAGraph Linux CUDA modes enable cpp_wrapper and return (True, prev).
    for ok_mode in (None, "default", "max-autotune-no-cudagraphs"):
        cfg = _FakeInductorCfg(initial=False)
        assert trainers_setup.configure_cuda_cpp_wrapper_for_compile(
            cuda_dev, compile_mode=ok_mode, inductor_config=cfg
        ) == (True, False)
        assert cfg.cpp_wrapper is True
        trainers_setup.restore_inductor_cpp_wrapper(False, inductor_config=cfg)
        assert cfg.cpp_wrapper is False

    # Default inductor_config=None resolves real torch._inductor.config and restores it.
    import torch._inductor.config as real_inductor_cfg

    orig_real = bool(real_inductor_cfg.cpp_wrapper)
    try:
        enabled, prev = trainers_setup.configure_cuda_cpp_wrapper_for_compile(
            cuda_dev, compile_mode="default"
        )
        assert enabled is True
        assert prev is orig_real
        assert bool(real_inductor_cfg.cpp_wrapper) is True
        trainers_setup.restore_inductor_cpp_wrapper(prev)
        assert bool(real_inductor_cfg.cpp_wrapper) is orig_real
    finally:
        real_inductor_cfg.cpp_wrapper = orig_real
