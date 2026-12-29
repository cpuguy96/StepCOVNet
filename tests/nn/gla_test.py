from __future__ import annotations

import pytest
import torch

from stepcovnet.nn import gla, gla_fla


def test_chunked_gla_matches_recurrent_and_step() -> None:
    torch.manual_seed(7)
    layer = gla.ChunkedGatedLinearAttention(d_model=16, n_heads=4, chunk_size=4).eval()
    x = torch.randn(2, 9, 16)
    valid_mask = torch.ones((2, 9), dtype=torch.bool)
    valid_mask[1, -2:] = False

    out_chunk = layer(x, valid_mask=valid_mask)
    out_rec = layer.forward_recurrent(x, valid_mask=valid_mask)
    assert torch.allclose(out_chunk, out_rec, atol=1e-4)

    # Single-step recurrence matches unmasked chunked output.
    state = layer.init_static_state(2, device=x.device)
    step_outs = []
    for t in range(x.shape[1]):
        y_t, state = layer.forward_step(x[:, t : t + 1, :], state)
        step_outs.append(y_t)
    assert torch.allclose(torch.cat(step_outs, dim=1), layer(x), atol=1e-4)


def test_bidirectional_chunked_gla_matches_separate_branches() -> None:
    torch.manual_seed(11)
    fwd = gla.ChunkedGatedLinearAttention(d_model=16, n_heads=4, chunk_size=4).eval()
    bwd = gla.ChunkedGatedLinearAttention(d_model=16, n_heads=4, chunk_size=4).eval()
    x = torch.randn(2, 7, 16)
    mask = torch.ones((2, 7), dtype=torch.bool)
    mask[0, -1] = False

    yf, yb = gla.bidirectional_chunked_gla_forward(fwd, bwd, x, valid_mask=mask)
    assert torch.allclose(yf, fwd(x, valid_mask=mask), atol=1e-4)
    ref_b = torch.flip(
        bwd(torch.flip(x, dims=[1]), valid_mask=torch.flip(mask, dims=[1])), dims=[1]
    )
    assert torch.allclose(yb, ref_b, atol=1e-4)


def test_chunked_gla_rejects_indivisible_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        gla.ChunkedGatedLinearAttention(d_model=10, n_heads=4)


def test_chunked_gla_scan_fp32_intra_grad_parity_on_sharp_decay() -> None:
    torch.manual_seed(19)
    b, h, seq_len, d_h, c = 2, 4, 32, 8, 16
    q = (torch.randn(b, h, seq_len, d_h) * (d_h**-0.5)).detach()
    k = torch.randn(b, h, seq_len, d_h).detach()
    v = torch.randn(b, h, seq_len, d_h).detach()
    # Sharp decay regime (log_a ~ -3.5) catches bf16 diagonal cancellation errors in dL/dlog_a.
    log_a = torch.full((b, h, seq_len, d_h), -3.5) + 0.1 * torch.randn(
        b, h, seq_len, d_h
    )
    tril = torch.tril(torch.ones((c, c), dtype=torch.bool)).view(1, 1, 1, c, c)

    # Exact fp32 fwd+bwd reference via step-by-step recurrence.
    q_r, k_r, v_r, la_r = [t.clone().requires_grad_(True) for t in (q, k, v, log_a)]
    state = torch.zeros(b, h, d_h, d_h)
    outs = []
    for t in range(seq_len):
        a_t = torch.exp(la_r[:, :, t, :])
        kv_t = torch.matmul(
            k_r[:, :, t, :].unsqueeze(-1), v_r[:, :, t, :].unsqueeze(-2)
        )
        state = state * a_t.unsqueeze(-1) + kv_t
        outs.append(torch.matmul(q_r[:, :, t, :].unsqueeze(-2), state).squeeze(-2))
    o_ref = torch.stack(outs, dim=2)
    grad_out = torch.randn_like(o_ref)
    (o_ref * grad_out).sum().backward()

    q_c, k_c, v_c, la_c = [t.clone().requires_grad_(True) for t in (q, k, v, log_a)]
    o_cpu = gla._chunked_gla_scan(
        q_c,
        k_c,
        v_c,
        la_c,
        seq_len=seq_len,
        chunk_size=c,
        n_heads=h,
        head_dim=d_h,
        tril_mask=tril,
        dev_type="cpu",
        is_fp16=False,
        compute_dtype=torch.float32,
    )
    (o_cpu * grad_out).sum().backward()
    assert torch.allclose(o_cpu, o_ref, atol=1e-5)
    for g_ref, g_got in (
        (q_r.grad, q_c.grad),
        (k_r.grad, k_c.grad),
        (v_r.grad, v_c.grad),
        (la_r.grad, la_c.grad),
    ):
        assert g_ref is not None and g_got is not None
        assert torch.allclose(g_got, g_ref, atol=1e-5)

    # TPU/XLA bf16 outer compute_dtype must keep attn_intra in fp32 so dL/dlog_a
    # retains tight cosine (>=0.9999) and low relative L2 error (<0.01) on sharp decay.
    q_t, k_t, v_t, la_t = (
        q.to(torch.bfloat16).requires_grad_(True),
        k.to(torch.bfloat16).requires_grad_(True),
        v.to(torch.bfloat16).requires_grad_(True),
        log_a.clone().requires_grad_(True),
    )
    o_tpu = gla._chunked_gla_scan(
        q_t,
        k_t,
        v_t,
        la_t,
        seq_len=seq_len,
        chunk_size=c,
        n_heads=h,
        head_dim=d_h,
        tril_mask=tril,
        dev_type="xla",
        is_fp16=False,
        compute_dtype=torch.bfloat16,
    )
    assert torch.isfinite(o_tpu).all()
    assert torch.allclose(o_tpu, o_ref, atol=2e-2, rtol=2e-2)
    (o_tpu * grad_out).sum().backward()
    assert la_r.grad is not None and la_t.grad is not None
    dla_cos = torch.nn.functional.cosine_similarity(
        la_t.grad.float().flatten(), la_r.grad.float().flatten(), dim=0
    ).item()
    dla_l2_rel = (
        (la_t.grad.float() - la_r.grad.float()).norm() / la_r.grad.float().norm()
    ).item()
    assert dla_cos >= 0.9999, f"dL/dlog_a cosine degraded: {dla_cos:.6f}"
    assert dla_l2_rel < 0.01, f"dL/dlog_a L2 rel error degraded: {dla_l2_rel:.6f}"


def _fake_chunk_gla_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, None]:
    """Exact BLHD step-by-step GLA recurrence matching ``fla.ops.gla.chunk_gla``."""
    b, seq_len, h, d_h = q.shape
    state = torch.zeros((b, h, d_h, d_h), device=q.device, dtype=torch.float32)
    outs = []
    for t in range(seq_len):
        a_t = torch.exp(g[:, t, :, :].float())
        kv_t = torch.matmul(
            k[:, t, :, :].float().unsqueeze(-1), v[:, t, :, :].float().unsqueeze(-2)
        )
        state = state * a_t.unsqueeze(-1) + kv_t
        o_t = torch.matmul(
            (q[:, t, :, :].float() * scale).unsqueeze(-2), state
        ).squeeze(-2)
        outs.append(o_t.to(v.dtype))
    return torch.stack(outs, dim=1), None


def test_gla_fla_dispatch_and_runtime_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ChunkedGatedLinearAttention & bidirectional BLHD dispatch and fallback."""
    import types

    monkeypatch.delenv("STEPCOVNET_DISABLE_FLA_GLA", raising=False)
    calls: list[tuple[tuple[int, ...], torch.dtype, float]] = []

    class _FakeFlaGla:
        @staticmethod
        def chunk_gla(
            qt: torch.Tensor,
            kt: torch.Tensor,
            vt: torch.Tensor,
            gt: torch.Tensor,
            *,
            scale: float,
        ) -> tuple[torch.Tensor, None]:
            assert qt.is_contiguous() and kt.is_contiguous()
            assert vt.is_contiguous() and gt.is_contiguous()
            assert gt.dtype == torch.float32
            calls.append((tuple(qt.shape), qt.dtype, scale))
            return _fake_chunk_gla_ref(qt, kt, vt, gt, scale=scale)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: types.SimpleNamespace(shared_memory_per_block_optin=80 * 1024),
    )
    orig_fla = gla_fla._fla_gla
    orig_disabled = gla_fla.is_runtime_disabled()
    orig_cache = gla_fla._CUDA_SHARED_MEM_CACHE
    torch.manual_seed(31)
    fwd = gla.ChunkedGatedLinearAttention(d_model=64, n_heads=2, chunk_size=8).eval()
    bwd = gla.ChunkedGatedLinearAttention(d_model=64, n_heads=2, chunk_size=8).eval()
    fwd_bf = fwd.to(torch.bfloat16)
    bwd_bf = bwd.to(torch.bfloat16)
    orig_resolve = fwd_bf._resolve_scan_mode
    try:
        gla_fla._fla_gla = _FakeFlaGla
        gla_fla.set_runtime_disabled(False)
        gla_fla._CUDA_SHARED_MEM_CACHE = {}

        x_bf = torch.randn(2, 17, 64, dtype=torch.bfloat16)
        vm = torch.ones((2, 17), dtype=torch.bool)
        vm[0, :2] = False
        vm[1, -3:] = False

        fwd_bf._resolve_scan_mode = lambda _x: ("cuda", False, torch.bfloat16)  # type: ignore[method-assign]
        out_fla = fwd_bf(x_bf, valid_mask=vm)
        out_ref = fwd_bf.forward_recurrent(x_bf, valid_mask=vm)
        assert calls == [((2, 17, 2, 32), torch.bfloat16, 32**-0.5)]
        assert out_fla.dtype == torch.bfloat16
        assert torch.allclose(out_fla.float(), out_ref.float(), atol=2e-2, rtol=2e-2)

        calls.clear()
        yf_fla, yb_fla = gla.bidirectional_chunked_gla_forward(
            fwd_bf, bwd_bf, x_bf, valid_mask=vm
        )
        assert calls == [((2, 17, 4, 32), torch.bfloat16, 32**-0.5)]
        assert torch.allclose(yf_fla.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
        yb_ref = torch.flip(
            bwd_bf.forward_recurrent(
                torch.flip(x_bf, dims=[1]), valid_mask=torch.flip(vm, [1])
            ),
            dims=[1],
        )
        assert torch.allclose(yb_fla.float(), yb_ref.float(), atol=2e-2, rtol=2e-2)

        # Fallback path inside forward (fp16 & bf16) and bidirectional forward.
        class _BrokenFlaGla:
            @staticmethod
            def chunk_gla(*_a: object, **_kw: object) -> tuple[torch.Tensor, None]:
                raise RuntimeError("simulated triton failure")

        gla_fla._fla_gla = _BrokenFlaGla
        for is_fp16 in (False, True):
            gla_fla.set_runtime_disabled(False)
            scan_dt = torch.float32 if is_fp16 else torch.bfloat16
            fwd_bf._resolve_scan_mode = (  # type: ignore[method-assign]
                lambda _x, _f=is_fp16, _dt=scan_dt: ("cuda", _f, _dt)
            )
            fb_out = fwd_bf(x_bf, valid_mask=vm)
            assert gla_fla.is_runtime_disabled() is True
            assert torch.allclose(fb_out.float(), out_ref.float(), atol=2e-2, rtol=2e-2)

        gla_fla.set_runtime_disabled(False)
        fwd_bf._resolve_scan_mode = lambda _x: ("cuda", False, torch.bfloat16)  # type: ignore[method-assign]
        yf_fb, yb_fb = gla.bidirectional_chunked_gla_forward(
            fwd_bf, bwd_bf, x_bf, valid_mask=vm
        )
        assert gla_fla.is_runtime_disabled() is True
        assert torch.allclose(yf_fb.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(yb_fb.float(), yb_ref.float(), atol=2e-2, rtol=2e-2)
    finally:
        gla_fla._fla_gla = orig_fla
        gla_fla.set_runtime_disabled(orig_disabled)
        gla_fla._CUDA_SHARED_MEM_CACHE = orig_cache
        fwd_bf._resolve_scan_mode = orig_resolve  # type: ignore[method-assign]


def test_gla_bf16_finish_output_fp32_master_weight_backward() -> None:
    """bf16 LayerNorm in train() mode keeps finite fp32 grads matching fp32 LN ref."""
    torch.manual_seed(47)
    mod_bf = gla.ChunkedGatedLinearAttention(
        d_model=32, n_heads=2, chunk_size=8
    ).train()
    mod_ref = gla.ChunkedGatedLinearAttention(
        d_model=32, n_heads=2, chunk_size=8
    ).train()
    mod_ref.load_state_dict(mod_bf.state_dict())

    x = torch.randn(2, 13, 32, dtype=torch.float32)
    o_f32 = torch.randn(2, 13, 2, 16, dtype=torch.float32, requires_grad=True)
    o_bf = o_f32.detach().to(torch.bfloat16).requires_grad_(True)
    grad_out = torch.randn(2, 13, 32, dtype=torch.float32)

    y_bf = mod_bf._finish_output(o_bf, x, blhd=True)
    y_ref = mod_ref._finish_output(o_f32, x, blhd=True)
    assert y_bf.dtype == torch.float32
    assert torch.allclose(y_bf, y_ref, atol=2e-2, rtol=2e-2)

    (y_bf * grad_out).sum().backward()
    (y_ref * grad_out).sum().backward()
    for name in (
        "group_norm.weight",
        "group_norm.bias",
        "out_gate.weight",
        "out_proj.weight",
    ):
        p_bf = dict(mod_bf.named_parameters())[name]
        p_ref = dict(mod_ref.named_parameters())[name]
        assert p_bf.grad is not None and p_ref.grad is not None
        assert p_bf.grad.dtype == torch.float32
        assert torch.isfinite(p_bf.grad).all()
        assert torch.allclose(p_bf.grad, p_ref.grad, atol=3e-2, rtol=3e-2), name


def test_gla_torch_compile_eager_with_fla_disable_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise fullgraph CPU compile and Dynamo disable boundaries on FLA path."""
    import types

    monkeypatch.delenv("STEPCOVNET_DISABLE_FLA_GLA", raising=False)
    torch.manual_seed(53)
    # (a) CPU path compiles cleanly with fullgraph=True (zero graph breaks).
    layer = gla.ChunkedGatedLinearAttention(d_model=32, n_heads=2, chunk_size=8).train()
    compiled_cpu = torch.compile(layer, backend="eager", fullgraph=True)
    x = torch.randn(2, 17, 32, requires_grad=True)
    vm = torch.ones((2, 17), dtype=torch.bool)
    vm[0, :2] = False
    vm[1, -3:] = False
    y = compiled_cpu(x, valid_mask=vm)
    y.square().mean().backward()
    assert torch.isfinite(y).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # (b) FLA-eligible path exercises @torch.compiler.disable() boundaries for
    # cold cache probes, warm dispatch, and Triton/RuntimeError fallback.
    calls: list[tuple[int, ...]] = []

    class _FakeFlaCompile:
        @staticmethod
        def chunk_gla(
            qt: torch.Tensor,
            kt: torch.Tensor,
            vt: torch.Tensor,
            gt: torch.Tensor,
            *,
            scale: float,
        ) -> tuple[torch.Tensor, None]:
            calls.append(tuple(qt.shape))
            return _fake_chunk_gla_ref(qt, kt, vt, gt, scale=scale)

    class _BrokenFlaCompile:
        @staticmethod
        def chunk_gla(*_a: object, **_kw: object) -> tuple[torch.Tensor, None]:
            raise RuntimeError("compile fallback test")

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: types.SimpleNamespace(shared_memory_per_block_optin=80 * 1024),
    )
    orig_fla = gla_fla._fla_gla
    orig_disabled = gla_fla.is_runtime_disabled()
    orig_cache = gla_fla._CUDA_SHARED_MEM_CACHE
    layer_bf = (
        gla.ChunkedGatedLinearAttention(d_model=64, n_heads=2, chunk_size=8)
        .to(torch.bfloat16)
        .train()
    )
    orig_resolve = layer_bf._resolve_scan_mode
    try:
        gla_fla._fla_gla = _FakeFlaCompile
        gla_fla.set_runtime_disabled(False)
        gla_fla._CUDA_SHARED_MEM_CACHE = {}
        layer_bf._resolve_scan_mode = lambda _x: ("cuda", False, torch.bfloat16)  # type: ignore[method-assign]
        compiled_fla = torch.compile(layer_bf, backend="eager")

        x_bf1 = torch.randn(2, 17, 64, dtype=torch.bfloat16, requires_grad=True)
        y_cold = compiled_fla(x_bf1, valid_mask=vm)
        y_cold.float().square().mean().backward()
        assert calls == [(2, 17, 2, 32)]
        assert not gla_fla.is_runtime_disabled()
        assert torch.isfinite(y_cold).all()
        assert x_bf1.grad is not None and torch.isfinite(x_bf1.grad).all()

        # Warm cache hit still dispatches cleanly through chunk_gla.
        x_bf2 = torch.randn(2, 17, 64, dtype=torch.bfloat16, requires_grad=True)
        y_warm = compiled_fla(x_bf2, valid_mask=vm)
        y_warm.float().square().mean().backward()
        assert len(calls) == 2
        assert not gla_fla.is_runtime_disabled()
        assert torch.isfinite(y_warm).all()

        # RuntimeError inside @torch.compiler.disable() triggers safe fallback.
        gla_fla._fla_gla = _BrokenFlaCompile
        x_bf3 = torch.randn(2, 17, 64, dtype=torch.bfloat16, requires_grad=True)
        y_fb = compiled_fla(x_bf3, valid_mask=vm)
        y_fb.float().square().mean().backward()
        assert gla_fla.is_runtime_disabled() is True
        assert torch.isfinite(y_fb).all()
        assert x_bf3.grad is not None and torch.isfinite(x_bf3.grad).all()
    finally:
        gla_fla._fla_gla = orig_fla
        gla_fla.set_runtime_disabled(orig_disabled)
        gla_fla._CUDA_SHARED_MEM_CACHE = orig_cache
        layer_bf._resolve_scan_mode = orig_resolve  # type: ignore[method-assign]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA + fla-core")
def test_gla_cuda_fla_end_to_end_fwd_bwd_and_compile_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unmocked CUDA fla-core parity for uni, bi, valid_mask, and torch.compile."""
    monkeypatch.delenv("STEPCOVNET_DISABLE_FLA_GLA", raising=False)
    orig_disabled = gla_fla.is_runtime_disabled()
    try:
        gla_fla.set_runtime_disabled(False)
        if gla_fla.get_fla_gla() is None:
            pytest.skip("fla-core is not installed")
        torch.manual_seed(0)
        b, seq_len, d_model, n_heads, c = 2, 73, 128, 4, 16
        head_dim = d_model // n_heads
        cuda_dev = torch.device("cuda", 0)
        if not gla_fla.fla_gla_eligible(
            cuda_dev, seq_len, head_dim, "cuda", torch.float16
        ):
            pytest.skip("CUDA device lacks required shared memory for fla-core GLA")

        fwd = gla.ChunkedGatedLinearAttention(
            d_model=d_model, n_heads=n_heads, chunk_size=c
        ).cuda()
        bwd = gla.ChunkedGatedLinearAttention(
            d_model=d_model, n_heads=n_heads, chunk_size=c
        ).cuda()
        vm = torch.ones((b, seq_len), device="cuda", dtype=torch.bool)
        vm[0, :3] = False
        vm[1, -5:] = False

        dtypes = [torch.float16]
        if gla_fla.fla_gla_eligible(
            cuda_dev, seq_len, head_dim, "cuda", torch.bfloat16
        ):
            dtypes.append(torch.bfloat16)

        for ac_dtype in dtypes:
            x_fla = torch.randn(b, seq_len, d_model, device="cuda", requires_grad=True)
            x_ref = x_fla.detach().clone().requires_grad_(True)
            go = torch.randn(b, seq_len, d_model, device="cuda")

            # Unidirectional + bidirectional under fla-core.
            gla_fla.set_runtime_disabled(False)
            with torch.amp.autocast("cuda", dtype=ac_dtype):
                y_fla = fwd(x_fla, valid_mask=vm)
                assert not gla_fla.is_runtime_disabled(), "silent FLA fallback on uni"
                yf_fla, yb_fla = gla.bidirectional_chunked_gla_forward(
                    fwd, bwd, x_fla, valid_mask=vm
                )
                assert not gla_fla.is_runtime_disabled(), "silent FLA fallback on bi"
            ((y_fla + yf_fla + yb_fla).float() * go).sum().backward()
            g_fla = x_fla.grad.detach().clone() if x_fla.grad is not None else None
            assert g_fla is not None and torch.isfinite(g_fla).all()

            # Reference via pure-PyTorch chunked scan.
            fwd.zero_grad(set_to_none=True)
            bwd.zero_grad(set_to_none=True)
            gla_fla.set_runtime_disabled(True)
            with torch.amp.autocast("cuda", dtype=ac_dtype):
                y_ref = fwd(x_ref, valid_mask=vm)
                yf_ref, yb_ref = gla.bidirectional_chunked_gla_forward(
                    fwd, bwd, x_ref, valid_mask=vm
                )
            ((y_ref + yf_ref + yb_ref).float() * go).sum().backward()
            gla_fla.set_runtime_disabled(False)
            g_ref = x_ref.grad.detach().clone() if x_ref.grad is not None else None
            assert g_ref is not None
            assert torch.allclose(y_fla.float(), y_ref.float(), atol=2e-2, rtol=2e-2)
            assert torch.allclose(yf_fla.float(), yf_ref.float(), atol=2e-2, rtol=2e-2)
            assert torch.allclose(yb_fla.float(), yb_ref.float(), atol=2e-2, rtol=2e-2)
            assert (
                torch.nn.functional.cosine_similarity(
                    g_fla.float().flatten(), g_ref.float().flatten(), dim=0
                ).item()
                > 0.995
            )

        # torch.compile fwd+bwd parity check with fla-core enabled (no silent fallback).
        fwd.zero_grad(set_to_none=True)
        gla_fla.set_runtime_disabled(False)
        x_c = torch.randn(b, seq_len, d_model, device="cuda", requires_grad=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            y_eager = fwd(x_c.detach(), valid_mask=vm)
        assert not gla_fla.is_runtime_disabled(), "silent FLA fallback on eager ref"
        if torch.cuda.is_available():
            compiled = torch.compile(fwd)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y_c = compiled(x_c, valid_mask=vm)
            assert not gla_fla.is_runtime_disabled(), (
                "silent FLA fallback on torch.compile"
            )
            assert torch.allclose(y_c.float(), y_eager.float(), atol=2e-2, rtol=2e-2)
            y_c.float().square().mean().backward()
            assert torch.isfinite(y_c).all()
            assert x_c.grad is not None and torch.isfinite(x_c.grad).all()
    finally:
        gla_fla.set_runtime_disabled(orig_disabled)
