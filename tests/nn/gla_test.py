from __future__ import annotations

import pytest
import torch

from stepcovnet.nn import gla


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
