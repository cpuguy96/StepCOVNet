from __future__ import annotations

import pytest
import torch

from stepcovnet.nn import deltanet
from stepcovnet.stage2 import weight_int8


def _make_valid_mask(batch: int, seq_len: int, device: torch.device) -> torch.Tensor:
    """Build a mask with trailing padded steps when ``seq_len > 2``."""
    mask = torch.ones((batch, seq_len), dtype=torch.bool, device=device)
    if seq_len > 2:
        mask[0, -min(3, seq_len - 1) :] = False
        if batch > 1:
            mask[1, -1:] = False
    return mask


@pytest.mark.parametrize(
    ("seq_len", "chunk_size"),
    [
        (0, 16),
        (1, 16),
        (15, 16),
        (16, 16),
        (30, 12),
        (32, 32),
        (70, 16),
        (256, 32),
        (384, 32),
    ],
)
def test_chunked_wy_deltanet_matches_recurrent_fwd_and_bwd(
    seq_len: int, chunk_size: int
) -> None:
    """Chunked WY scan matches sequential DeltaNet in forward and gradients."""
    torch.manual_seed(42)
    b, d_model, n_heads = 2, 32, 4
    layer = deltanet.ChunkedGatedDeltaNet(
        d_model=d_model, n_heads=n_heads, chunk_size=chunk_size
    )
    x = torch.randn((b, seq_len, d_model), requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    valid_mask = _make_valid_mask(b, seq_len, x.device)

    out_chunk = layer(x, valid_mask=valid_mask, recurrent=False)
    out_ref = layer(x_ref, valid_mask=valid_mask, recurrent=True)

    assert out_chunk.shape == (b, seq_len, d_model)
    if seq_len == 0:
        assert torch.equal(out_chunk, out_ref)
        return

    fwd_diff = (out_chunk - out_ref).abs().max().item()
    assert fwd_diff < 1e-4, f"Forward max diff {fwd_diff:.2e} >= 1e-4"

    weights = torch.randn_like(out_chunk)
    grads_chunk = torch.autograd.grad(
        (out_chunk * weights).sum(),
        [x, *layer.parameters()],
        allow_unused=True,
    )
    grads_ref = torch.autograd.grad(
        (out_ref * weights).sum(),
        [x_ref, *layer.parameters()],
        allow_unused=True,
    )
    for idx, (gc, gr) in enumerate(zip(grads_chunk, grads_ref, strict=True)):
        assert (gc is None) == (gr is None), f"Grad None mismatch at {idx}"
        if gc is not None and gr is not None:
            grad_diff = (gc - gr).abs().max().item()
            assert grad_diff < 1e-4, (
                f"Grad max diff {grad_diff:.2e} >= 1e-4 at tensor {idx}"
            )


def test_recurrent_ref_empty_sequence() -> None:
    """Pure recurrent reference handles zero-length sequences cleanly."""
    q = torch.empty((2, 4, 0, 8))
    k = torch.empty((2, 4, 0, 8))
    v = torch.empty((2, 4, 0, 8))
    log_a = torch.empty((2, 4, 0))
    beta = torch.empty((2, 4, 0))
    out = deltanet.gated_deltanet_recurrent_ref(q, k, v, log_a, beta)
    assert out.shape == (2, 4, 0, 8)


def test_bidirectional_deltanet_matches_separate_branches_and_fallback() -> None:
    """Head-packed bidirectional forward matches flipped independent branches."""
    torch.manual_seed(7)
    b, seq_len, d_model = 2, 50, 32
    x = torch.randn((b, seq_len, d_model), requires_grad=True)
    x_sep = x.detach().clone().requires_grad_(True)
    mask = _make_valid_mask(b, seq_len, x.device)

    dn_fwd = deltanet.ChunkedGatedDeltaNet(d_model=d_model, n_heads=4, chunk_size=16)
    dn_bwd = deltanet.ChunkedGatedDeltaNet(d_model=d_model, n_heads=4, chunk_size=16)

    yf_pack, yb_pack = deltanet.bidirectional_gated_deltanet_forward(
        dn_fwd, dn_bwd, x, valid_mask=mask
    )
    yf_sep = dn_fwd(x_sep, valid_mask=mask)
    yb_sep = torch.flip(
        dn_bwd(
            torch.flip(x_sep, dims=[1]),
            valid_mask=torch.flip(mask, dims=[1]),
        ),
        dims=[1],
    )
    assert (yf_pack - yf_sep).abs().max().item() < 1e-5
    assert (yb_pack - yb_sep).abs().max().item() < 1e-5

    loss_pack = (yf_pack + 0.5 * yb_pack).square().sum()
    loss_sep = (yf_sep + 0.5 * yb_sep).square().sum()
    gx_pack = torch.autograd.grad(loss_pack, x)[0]
    gx_sep = torch.autograd.grad(loss_sep, x_sep)[0]
    assert (gx_pack - gx_sep).abs().max().item() < 1e-5

    # Mismatched chunk_size hits fallback branch cleanly.
    dn_bwd_alt = deltanet.ChunkedGatedDeltaNet(d_model=d_model, n_heads=4, chunk_size=8)
    yf_fb, yb_fb = deltanet.bidirectional_gated_deltanet_forward(
        dn_fwd, dn_bwd_alt, x.detach(), valid_mask=mask
    )
    assert yf_fb.shape == (b, seq_len, d_model)
    assert yb_fb.shape == (b, seq_len, d_model)

    empty = torch.empty((b, 0, d_model))
    ef, eb = deltanet.bidirectional_gated_deltanet_forward(dn_fwd, dn_bwd, empty)
    assert ef.shape == (b, 0, d_model)
    assert eb.shape == (b, 0, d_model)


def test_deltanet_padding_invariance() -> None:
    """Corrupting masked tail beats leaves valid outputs and grads invariant."""
    torch.manual_seed(11)
    b, seq_len, d_model = 2, 41, 32
    valid_mask = torch.ones((b, seq_len), dtype=torch.bool)
    valid_mask[0, 30:] = False
    valid_mask[1, 35:] = False

    base_x = torch.randn((b, seq_len, d_model))
    alt_x = base_x.clone()
    alt_x[~valid_mask] = 999.0

    dn_fwd = deltanet.ChunkedGatedDeltaNet(d_model=d_model, n_heads=4, chunk_size=16)
    dn_bwd = deltanet.ChunkedGatedDeltaNet(d_model=d_model, n_heads=4, chunk_size=16)

    x1 = base_x.clone().requires_grad_(True)
    x2 = alt_x.clone().requires_grad_(True)
    y1_f, y1_b = deltanet.bidirectional_gated_deltanet_forward(
        dn_fwd, dn_bwd, x1, valid_mask=valid_mask
    )
    y2_f, y2_b = deltanet.bidirectional_gated_deltanet_forward(
        dn_fwd, dn_bwd, x2, valid_mask=valid_mask
    )

    assert torch.allclose(y1_f[valid_mask], y2_f[valid_mask], atol=1e-6)
    assert torch.allclose(y1_b[valid_mask], y2_b[valid_mask], atol=1e-6)

    w = torch.randn_like(y1_f) * valid_mask.unsqueeze(-1)
    g1 = torch.autograd.grad(((y1_f + y1_b) * w).sum(), x1)[0]
    g2 = torch.autograd.grad(((y2_f + y2_b) * w).sum(), x2)[0]
    assert torch.allclose(g1[valid_mask], g2[valid_mask], atol=1e-6)


def test_deltanet_zero_grounding_exact() -> None:
    """Zero inputs yield exact 0.0 outputs even with trained non-zero weights."""
    torch.manual_seed(99)
    dn_fwd = deltanet.ChunkedGatedDeltaNet(d_model=32, n_heads=4, chunk_size=16)
    dn_bwd = deltanet.ChunkedGatedDeltaNet(d_model=32, n_heads=4, chunk_size=16)
    with torch.no_grad():
        for p in list(dn_fwd.parameters()) + list(dn_bwd.parameters()):
            p.copy_(torch.randn_like(p) * 0.5 + 0.3)

    zeros = torch.zeros((2, 48, 32))
    out_uni = dn_fwd(zeros)
    out_f, out_b = deltanet.bidirectional_gated_deltanet_forward(dn_fwd, dn_bwd, zeros)
    assert float(out_uni.abs().max().item()) == 0.0
    assert float(out_f.abs().max().item()) == 0.0
    assert float(out_b.abs().max().item()) == 0.0


def test_deltanet_bf16_autocast_stability() -> None:
    """Running under bf16 autocast keeps fp32 WY scan stable and accurate."""
    torch.manual_seed(23)
    layer = deltanet.ChunkedGatedDeltaNet(d_model=32, n_heads=4, chunk_size=16)
    x = torch.randn((2, 72, 32), requires_grad=True)
    valid_mask = _make_valid_mask(2, 72, x.device)

    ref_fp32 = layer(x.detach(), valid_mask=valid_mask, recurrent=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = layer(x, valid_mask=valid_mask, recurrent=False)
        loss = out_bf16.square().sum()
    loss.backward()

    assert torch.isfinite(out_bf16).all()
    assert (out_bf16.float() - ref_fp32).abs().max().item() < 2e-2
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_deltanet_torch_compile_fullgraph() -> None:
    """Both unidirectional and bidirectional paths compile with fullgraph=True."""
    torch.manual_seed(31)
    dn_fwd = deltanet.ChunkedGatedDeltaNet(d_model=32, n_heads=4, chunk_size=16)
    dn_bwd = deltanet.ChunkedGatedDeltaNet(d_model=32, n_heads=4, chunk_size=16)

    x = torch.randn((2, 48, 32), requires_grad=True)
    mask = _make_valid_mask(2, 48, x.device)

    compiled_uni = torch.compile(dn_fwd, backend="eager", fullgraph=True)
    out_uni = compiled_uni(x, valid_mask=mask)
    out_uni.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    x2 = torch.randn((2, 48, 32), requires_grad=True)
    compiled_bi = torch.compile(
        lambda inp, vm: deltanet.bidirectional_gated_deltanet_forward(
            dn_fwd, dn_bwd, inp, valid_mask=vm
        ),
        backend="eager",
        fullgraph=True,
    )
    yf, yb = compiled_bi(x2, mask)
    (yf + yb).sum().backward()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()


def test_block_unitriangular_inv_adversarial_aligned_keys() -> None:
    """Block inversion avoids A^16 cancellation at C=32/64 under aligned keys."""
    for c in (12, 16, 32, 64):
        k = torch.zeros((1, 1, 1, c, 32))
        k[..., 0] = torch.tensor([(-1.0) ** i for i in range(c)])
        kk = torch.matmul(k, k.transpose(-1, -2))
        mask = torch.tril(torch.ones((c, c), dtype=torch.bool), diagonal=-1)
        mat_a = torch.where(mask, 0.99 * kk, 0.0)
        inv_t = deltanet._block_unitriangular_inv(mat_a)
        res = (
            (torch.matmul(inv_t, torch.eye(c) + mat_a) - torch.eye(c))
            .abs()
            .max()
            .item()
        )
        assert res < 1e-5, f"c={c} residual {res:.2e} >= 1e-5"

    # Full chunk_size=32 forward + backward parity on adversarial alternating keys.
    b, h, seq_len, d_h = 1, 2, 96, 16
    q = torch.randn((b, h, seq_len, d_h), requires_grad=True)
    k_base = torch.zeros((b, h, seq_len, d_h))
    k_base[..., 0] = torch.tensor([(-1.0) ** i for i in range(seq_len)])
    k_base = k_base + 0.05 * torch.randn((b, h, seq_len, d_h))
    k = (k_base / k_base.norm(dim=-1, keepdim=True)).detach().requires_grad_(True)
    v = torch.randn((b, h, seq_len, d_h), requires_grad=True)
    log_a = torch.full((b, h, seq_len), -0.005, requires_grad=True)
    beta = torch.full((b, h, seq_len), 0.99, requires_grad=True)

    out_wy = deltanet._chunked_wy_deltanet_scan(q, k, v, log_a, beta, chunk_size=32)
    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    la_r = log_a.detach().clone().requires_grad_(True)
    b_r = beta.detach().clone().requires_grad_(True)
    out_ref = deltanet.gated_deltanet_recurrent_ref(q_r, k_r, v_r, la_r, b_r)
    assert (out_wy - out_ref).abs().max().item() < 1e-4

    w = torch.randn_like(out_wy)
    g_wy = torch.autograd.grad((out_wy * w).sum(), [q, k, v, log_a, beta])
    g_ref = torch.autograd.grad((out_ref * w).sum(), [q_r, k_r, v_r, la_r, b_r])
    for gw, gr in zip(g_wy, g_ref, strict=True):
        assert torch.isfinite(gw).all()
        assert (gw - gr).abs().max().item() < 1e-3


def test_deltanet_25_step_adamw_bf16_l1024_stability() -> None:
    """25 AdamW steps at L=1024, chunk_size=32, lr=5e-4 in bf16 stay finite."""
    torch.manual_seed(101)
    dn_fwd = deltanet.ChunkedGatedDeltaNet(d_model=64, n_heads=4, chunk_size=32)
    dn_bwd = deltanet.ChunkedGatedDeltaNet(d_model=64, n_heads=4, chunk_size=32)
    opt = torch.optim.AdamW(
        list(dn_fwd.parameters()) + list(dn_bwd.parameters()), lr=5e-4
    )
    for step in range(25):
        opt.zero_grad()
        x = torch.randn((2, 1024, 64))
        vm = torch.ones((2, 1024), dtype=torch.bool)
        vm[0, 777:] = False
        x[0, 777:] = 0.0
        if step % 5 == 0:
            x[1, :64] = 0.0
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            yf, yb = deltanet.bidirectional_gated_deltanet_forward(
                dn_fwd, dn_bwd, x, valid_mask=vm
            )
            loss = (0.5 * (yf + yb) - 0.1).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        for p in list(dn_fwd.parameters()) + list(dn_bwd.parameters()):
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        torch.nn.utils.clip_grad_norm_(
            list(dn_fwd.parameters()) + list(dn_bwd.parameters()), 1.0
        )
        opt.step()

    zeros = torch.zeros((1, 64, 64))
    zf, zb = deltanet.bidirectional_gated_deltanet_forward(dn_fwd, dn_bwd, zeros)
    assert float(zf.abs().max().item()) == 0.0
    assert float(zb.abs().max().item()) == 0.0


@pytest.mark.parametrize("seq_len", [1, 16, 37])
def test_deltanet_forward_step_matches_full_and_static_in_place(seq_len: int) -> None:
    """O(1) forward_step matches full forward (<= 1e-4) with zero-alloc static copy."""
    torch.manual_seed(55)
    b, d_model, n_heads, chunk_size = 2, 32, 4, 16
    layer = deltanet.ChunkedGatedDeltaNet(
        d_model=d_model, n_heads=n_heads, chunk_size=chunk_size, dropout=0.1
    ).eval()
    x = torch.randn((b, seq_len, d_model))

    with torch.no_grad():
        y_full = layer(x, recurrent=False)
        y_rec = layer(x, recurrent=True)

        # Static dict state (in-place buffer update for CUDAGraph compatibility).
        stat_state = layer.init_static_state(b, x.device, x.dtype)
        assert set(stat_state.keys()) == {"state"}
        buf = stat_state["state"]
        assert tuple(buf.shape) == (b, n_heads, d_model // n_heads, d_model // n_heads)
        assert buf.dtype == torch.float32
        buf_ptr = buf.data_ptr()

        stat_steps: list[torch.Tensor] = []
        dyn_state: torch.Tensor | dict[str, torch.Tensor] | None = None
        dyn_steps: list[torch.Tensor] = []
        for t in range(seq_len):
            y_stat_t, ret_state = layer.forward_step(x[:, t : t + 1, :], stat_state)
            assert ret_state is stat_state
            assert stat_state["state"].data_ptr() == buf_ptr
            stat_steps.append(y_stat_t)

            y_dyn_t, dyn_state = layer.forward_step(x[:, t : t + 1, :], dyn_state)
            assert isinstance(dyn_state, torch.Tensor)
            dyn_steps.append(y_dyn_t)

        y_stat = torch.cat(stat_steps, dim=1)
        y_dyn = torch.cat(dyn_steps, dim=1)

    assert (y_stat - y_full).abs().max().item() <= 1e-4
    assert (y_stat - y_rec).abs().max().item() <= 1e-6
    assert (y_dyn - y_stat).abs().max().item() == 0.0

    # Zero inputs preserve exact zero-grounding across forward_step.
    zero_state = layer.init_static_state(1, x.device, x.dtype)
    with torch.no_grad():
        y_zero, _ = layer.forward_step(torch.zeros((1, 1, d_model)), zero_state)
    assert float(y_zero.abs().max().item()) == 0.0


def test_deltanet_fused_qkv_state_dict_compat_and_eval_mutation_safety() -> None:
    """Fused QKV keeps legacy state_dict keys and stays fresh across eval updates."""
    torch.manual_seed(77)
    layer = deltanet.ChunkedGatedDeltaNet(d_model=32, n_heads=4, chunk_size=16)
    expected_keys = {
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "a_proj.weight",
        "a_proj.bias",
        "b_proj.weight",
        "b_proj.bias",
        "out_gate.weight",
        "group_norm.scale",
        "out_proj.weight",
    }
    assert set(layer.state_dict().keys()) == expected_keys

    x = torch.randn((2, 32, 32))
    layer.eval()
    sd_a = {k: v.clone() for k, v in layer.state_dict().items()}
    sd_b = {k: v.clone() for k, v in layer.state_dict().items()}
    sd_b["q_proj.weight"] = sd_b["q_proj.weight"] + 0.5

    layer.load_state_dict(sd_a, assign=True)
    with torch.no_grad():
        y_a = layer(x)

    layer.load_state_dict(sd_b, assign=True)
    with torch.no_grad():
        y_b = layer(x)
    assert (y_b - y_a).abs().max().item() > 1e-2

    # In-place .data mutation in eval() must not serve stale fused weights.
    with torch.no_grad():
        layer.q_proj.weight.data.copy_(sd_a["q_proj.weight"])
        y_reverted = layer(x)
    assert torch.allclose(y_reverted, y_a, atol=1e-6)


def test_deltanet_weight_int8_packing_compat() -> None:
    """ChunkedGatedDeltaNet runs cleanly after pack_selection_weight_int8."""
    torch.manual_seed(79)
    layer = deltanet.ChunkedGatedDeltaNet(d_model=32, n_heads=4, chunk_size=16).eval()
    x = torch.randn((2, 32, 32))
    with torch.no_grad():
        y_fp = layer(x)

    packed_count = weight_int8.pack_selection_weight_int8(
        layer, enabled=True, include_attention=True, min_numel=1
    )
    assert packed_count >= 3
    assert isinstance(layer.q_proj, weight_int8.WeightInt8Linear)
    with torch.no_grad():
        y_int8 = layer(x)
        y_step, _ = layer.forward_step(x[:, :1, :])
    assert torch.isfinite(y_int8).all()
    assert torch.isfinite(y_step).all()
    assert (y_int8 - y_fp).abs().max().item() < 5e-2

    weight_int8.pack_selection_weight_int8(
        layer, enabled=False, include_attention=True, min_numel=1
    )
    assert isinstance(layer.q_proj, torch.nn.Linear)
    with torch.no_grad():
        y_restored = layer(x)
    assert torch.allclose(y_restored, y_fp, atol=1e-6)


def test_deltanet_scan_bf16_and_xla_fallback_parity() -> None:
    """Scan matches recurrent ref in fp32 (<1e-4) and bf16 (<5e-3) + XLA path."""
    torch.manual_seed(88)
    b, h, seq_len, d_h = 2, 2, 128, 16
    q = torch.randn((b, h, seq_len, d_h), requires_grad=True)
    k_raw = torch.randn((b, h, seq_len, d_h))
    k = (k_raw / k_raw.norm(dim=-1, keepdim=True)).detach().requires_grad_(True)
    v = (torch.randn((b, h, seq_len, d_h)) * 0.1).detach().requires_grad_(True)
    log_a = torch.full((b, h, seq_len), -0.08, requires_grad=True)
    beta = torch.full((b, h, seq_len), 0.6, requires_grad=True)

    out_ref = deltanet.gated_deltanet_recurrent_ref(q, k, v, log_a, beta)
    out_fp32 = deltanet._chunked_wy_deltanet_scan(q, k, v, log_a, beta, chunk_size=32)
    assert (out_fp32 - out_ref).abs().max().item() < 1e-4

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = deltanet._chunked_wy_deltanet_scan(
            q, k, v, log_a, beta, chunk_size=32
        )
    assert (out_bf16 - out_ref).abs().max().item() < 5e-3

    w = torch.randn_like(out_ref) / (out_ref.numel() ** 0.5)
    g_bf16 = torch.autograd.grad((out_bf16 * w).sum(), [q, k, v, log_a, beta])
    g_ref = torch.autograd.grad((out_ref * w).sum(), [q, k, v, log_a, beta])
    for gb, gr in zip(g_bf16, g_ref, strict=True):
        assert torch.isfinite(gb).all()
        assert (gb - gr).abs().max().item() < 5e-3

    # Check _resolve_tc_dtype directly across autocast and tensor dtypes.
    assert deltanet._resolve_tc_dtype(q, v) == ("cpu", torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        assert deltanet._resolve_tc_dtype(q, v) == ("cpu", torch.bfloat16)
    assert deltanet._resolve_tc_dtype(q, v.to(torch.float16)) == ("cpu", torch.float16)
    assert deltanet._resolve_tc_dtype(q.to(torch.bfloat16), v) == (
        "cpu",
        torch.bfloat16,
    )

    # Verify XLA fallback path (_block_unitriangular_inv) matches solve_triangular.
    orig_resolve = deltanet._resolve_tc_dtype
    try:
        deltanet._resolve_tc_dtype = lambda _q, _v: ("xla", torch.bfloat16)
        out_xla = deltanet._chunked_wy_deltanet_scan(
            q.detach(),
            k.detach(),
            v.detach(),
            log_a.detach(),
            beta.detach(),
            chunk_size=32,
        )
    finally:
        deltanet._resolve_tc_dtype = orig_resolve
    assert (out_xla - out_bf16.detach()).abs().max().item() < 1e-4


def test_deltanet_fla_capability_gate_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fla-core dispatch gates on head_dim/dtype-aware shared mem and falls back."""
    monkeypatch.delenv("STEPCOVNET_DISABLE_FLA_DELTANET", raising=False)
    q = torch.randn((2, 4, 16, 32))
    k = torch.randn((2, 4, 16, 32))
    v = torch.randn((2, 4, 16, 32))
    q_d64 = torch.randn((2, 4, 16, 64))
    v_d64 = torch.randn((2, 4, 16, 64))
    q_d15 = torch.randn((2, 4, 16, 15))
    v_d15 = torch.randn((2, 4, 16, 15))
    q_d16 = torch.randn((2, 4, 16, 16))
    v_d16 = torch.randn((2, 4, 16, 16))
    q_d31 = torch.randn((2, 4, 16, 31))
    v_d31 = torch.randn((2, 4, 16, 31))
    la = -torch.rand((2, 4, 16))
    be = torch.rand((2, 4, 16))

    # CPU always stays on pure-PyTorch WY scan.
    assert deltanet._supports_fla_deltanet(q, v)[0] is False

    # Simulate CUDA across fp16/bf16/fp32 and 48 / 64 / 80 KiB GPUs.
    calls: list[tuple[tuple[int, ...], float | None]] = []

    class _FakeFlaMod:
        @staticmethod
        def chunk_gated_delta_rule(
            qt: torch.Tensor,
            kt: torch.Tensor,
            vt: torch.Tensor,
            *,
            g: torch.Tensor,
            beta: torch.Tensor,
            scale: float | None = None,
        ) -> tuple[torch.Tensor, None]:
            del kt, vt, g, beta
            calls.append((tuple(qt.shape), scale))
            return qt.float() * 2.0, None

    tc_dtype_cell = [torch.float16]
    shmem_limit = [48 * 1024]
    monkeypatch.setattr(deltanet, "_fla_gated_delta_rule", _FakeFlaMod)
    monkeypatch.setattr(deltanet, "_FLA_RUNTIME_DISABLED", False)
    monkeypatch.setattr(
        deltanet, "_resolve_tc_dtype", lambda _q, _v: ("cuda", tc_dtype_cell[0])
    )
    monkeypatch.setattr(
        deltanet, "_cuda_shared_memory_per_block", lambda _d: shmem_limit[0]
    )

    assert deltanet._min_fla_shared_mem_bytes(32, torch.float16) == 64 * 1024
    assert deltanet._min_fla_shared_mem_bytes(33, torch.float16) == 80 * 1024
    assert deltanet._min_fla_shared_mem_bytes(32, torch.bfloat16) == 80 * 1024
    assert deltanet._min_fla_shared_mem_bytes(64, torch.float16) == 80 * 1024

    # fp16 + Dh <= 32: enabled at SM 7.5 64 KiB opt-in, disabled below it.
    assert deltanet._supports_fla_deltanet(q, v)[0] is False
    shmem_limit[0] = 64 * 1024 - 1
    assert deltanet._supports_fla_deltanet(q, v)[0] is False
    shmem_limit[0] = 64 * 1024
    assert deltanet._supports_fla_deltanet(q, v) == (True, torch.float16)
    assert deltanet._supports_fla_deltanet(q_d16, v_d16) == (True, torch.float16)

    # fp16 + Dh == 64 or asymmetric (q_d32, v_d64) / (q_d64, v_d32): gated at >= 80 KiB.
    assert deltanet._supports_fla_deltanet(q_d64, v_d64)[0] is False
    assert deltanet._supports_fla_deltanet(q, v_d64)[0] is False
    assert deltanet._supports_fla_deltanet(q_d64, v)[0] is False
    shmem_limit[0] = 80 * 1024 - 1
    assert deltanet._supports_fla_deltanet(q_d64, v_d64)[0] is False
    assert deltanet._supports_fla_deltanet(q, v_d64)[0] is False
    assert deltanet._supports_fla_deltanet(q_d64, v)[0] is False
    shmem_limit[0] = 80 * 1024
    assert deltanet._supports_fla_deltanet(q, v_d64) == (True, torch.float16)
    assert deltanet._supports_fla_deltanet(q_d64, v) == (True, torch.float16)
    assert deltanet._supports_fla_deltanet(q_d64, v_d64) == (True, torch.float16)

    # Guard checks: min(k_dim, v_dim) < 16, odd K/V dims, seq_len <= 1, and CUDA fp32.
    assert deltanet._supports_fla_deltanet(q_d15, v)[0] is False
    assert deltanet._supports_fla_deltanet(q, v_d15)[0] is False
    assert deltanet._supports_fla_deltanet(q_d31, v)[0] is False
    assert deltanet._supports_fla_deltanet(q, v_d31)[0] is False
    assert deltanet._supports_fla_deltanet(q[:, :, :1, :], v[:, :, :1, :])[0] is False
    tc_dtype_cell[0] = torch.float32
    shmem_limit[0] = 101376
    assert deltanet._supports_fla_deltanet(q, v)[0] is False

    # bf16 stays gated at >= 80 KiB even for Dh <= 32 (SM 7.5 has no native BF16 TC).
    tc_dtype_cell[0] = torch.bfloat16
    shmem_limit[0] = 64 * 1024
    assert deltanet._supports_fla_deltanet(q, v)[0] is False
    shmem_limit[0] = 80 * 1024 - 1
    assert deltanet._supports_fla_deltanet(q, v)[0] is False
    shmem_limit[0] = 80 * 1024
    assert deltanet._supports_fla_deltanet(q, v) == (True, torch.bfloat16)
    shmem_limit[0] = 101376
    assert deltanet._supports_fla_deltanet(q, v) == (True, torch.bfloat16)

    monkeypatch.setenv("STEPCOVNET_DISABLE_FLA_DELTANET", "1")
    assert deltanet._supports_fla_deltanet(q, v)[0] is False
    assert deltanet._supports_fla_deltanet(q_d64, v_d64)[0] is False
    tc_dtype_cell[0] = torch.float16
    shmem_limit[0] = 64 * 1024
    assert deltanet._supports_fla_deltanet(q, v)[0] is False
    monkeypatch.delenv("STEPCOVNET_DISABLE_FLA_DELTANET")

    # Verify actual _run_scan dispatch in fp16 at SM 7.5 64 KiB opt-in.
    layer = deltanet.ChunkedGatedDeltaNet(d_model=128, n_heads=4, chunk_size=16)
    out_fla_fp16 = layer._run_scan(
        q,
        k,
        v,
        la,
        be,
        chunk_size=16,
        strict_tril_mask=layer._strict_tril_mask,
        causal_tril_mask=layer._causal_tril_mask,
        eye_c=layer._eye_c,
        eye_dh=layer._eye_dh,
    )
    assert calls == [((2, 16, 4, 32), 1.0)]
    assert out_fla_fp16.dtype == torch.float32
    torch.testing.assert_close(out_fla_fp16, q.to(torch.float16).float() * 2.0)

    calls.clear()
    tc_dtype_cell[0] = torch.bfloat16
    shmem_limit[0] = 101376
    out_fla = layer._run_scan(
        q,
        k,
        v,
        la,
        be,
        chunk_size=16,
        strict_tril_mask=layer._strict_tril_mask,
        causal_tril_mask=layer._causal_tril_mask,
        eye_c=layer._eye_c,
        eye_dh=layer._eye_dh,
    )
    assert calls == [((2, 16, 4, 32), 1.0)]
    assert out_fla.dtype == torch.float32
    torch.testing.assert_close(out_fla, q.to(torch.bfloat16).float() * 2.0)

    # RuntimeError and Triton OutOfResources/CompilationError fall back cleanly;
    # unrelated exceptions propagate instead of silently disabling fla-core.
    _FakeTritonError = type(
        "TritonError", (Exception,), {"__module__": "triton.errors"}
    )
    _FakeOutOfResources = type(
        "OutOfResources",
        (_FakeTritonError,),
        {"__module__": "triton.runtime.errors"},
    )
    _FakeCompilationError = type(
        "CompilationError",
        (_FakeTritonError,),
        {"__module__": "triton.compiler.errors"},
    )

    for exc_to_raise in (
        RuntimeError("simulated shared memory error"),
        _FakeOutOfResources("out of resources: shared memory"),
        _FakeCompilationError("failed to compile"),
    ):
        deltanet._FLA_RUNTIME_DISABLED = False

        class _BrokenFlaMod:
            @staticmethod
            def chunk_gated_delta_rule(
                *_a: object,
                _exc: Exception = exc_to_raise,
                **_kw: object,
            ) -> tuple[torch.Tensor, None]:
                raise _exc

        monkeypatch.setattr(deltanet, "_fla_gated_delta_rule", _BrokenFlaMod)
        out_fb = layer._run_scan(
            q,
            k,
            v,
            la,
            be,
            chunk_size=16,
            strict_tril_mask=layer._strict_tril_mask,
            causal_tril_mask=layer._causal_tril_mask,
            eye_c=layer._eye_c,
            eye_dh=layer._eye_dh,
        )
        assert deltanet._FLA_RUNTIME_DISABLED is True
        assert out_fb.shape == q.shape
        assert torch.isfinite(out_fb).all()

    deltanet._FLA_RUNTIME_DISABLED = False

    class _BugFlaMod:
        @staticmethod
        def chunk_gated_delta_rule(
            *_a: object, **_kw: object
        ) -> tuple[torch.Tensor, None]:
            raise ValueError("unexpected programmer bug")

    monkeypatch.setattr(deltanet, "_fla_gated_delta_rule", _BugFlaMod)
    with pytest.raises(ValueError, match="unexpected programmer bug"):
        layer._run_scan(
            q,
            k,
            v,
            la,
            be,
            chunk_size=16,
            strict_tril_mask=layer._strict_tril_mask,
            causal_tril_mask=layer._causal_tril_mask,
            eye_c=layer._eye_c,
            eye_dh=layer._eye_dh,
        )
    assert deltanet._FLA_RUNTIME_DISABLED is False


def test_deltanet_optional_fla_import_guard_and_edge_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise optional fla ImportError, CUDA shmem cache, compiled hooks, and edges."""
    import builtins
    import importlib.util
    import types

    monkeypatch.delenv("STEPCOVNET_DISABLE_FLA_DELTANET", raising=False)

    # 1. Optional `fla` ImportError branch via scoped builtins.__import__ guard.

    orig_import = builtins.__import__

    def _no_fla_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "fla" or name.startswith("fla."):
            raise ImportError("simulated missing fla")
        return orig_import(name, *args, **kwargs)  # type: ignore[arg-type]

    tmp_name = "_stepcovnet_deltanet_no_fla_probe"
    builtins.__import__ = _no_fla_import  # type: ignore[assignment]
    try:
        spec = importlib.util.spec_from_file_location(tmp_name, deltanet.__file__)
        assert spec is not None and spec.loader is not None
        probe_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe_mod)
        # Lazy import: module load never imports `fla` eagerly.
        assert probe_mod._fla_gated_delta_rule is probe_mod._FLA_UNRESOLVED
        assert probe_mod._get_fla_gated_delta_rule() is None
        assert probe_mod._fla_gated_delta_rule is None
        # Second call returns cached None cleanly.
        assert probe_mod._get_fla_gated_delta_rule() is None
        # CUDA bf16 tensor with sufficient shared memory still disables FLA when unavailable.
        probe_mod._CUDA_SHARED_MEM_CACHE[0] = (
            probe_mod._MIN_FLA_SHARED_MEM_BYTES_DEFAULT
        )
        fake_cuda_q = types.SimpleNamespace(
            device=torch.device("cuda", 0),
            dtype=torch.bfloat16,
            shape=(1, 2, 4, 16),
        )
        with torch.amp.autocast("cuda", enabled=False):
            assert probe_mod._supports_fla_deltanet(fake_cuda_q, fake_cuda_q) == (
                False,
                torch.bfloat16,
            )
    finally:
        builtins.__import__ = orig_import

    # 2. _cuda_shared_memory_per_block cache miss, hit, and exception fallback.
    orig_shmem_cache = deltanet._CUDA_SHARED_MEM_CACHE
    deltanet._CUDA_SHARED_MEM_CACHE = {}
    try:
        fake_props = types.SimpleNamespace(shared_memory_per_block_optin=98304)
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _idx: fake_props
        )
        dev0 = torch.device("cuda", 0)
        assert deltanet._cuda_shared_memory_per_block(dev0) == 98304
        assert deltanet._cuda_shared_memory_per_block(dev0) == 98304

        def _boom(_idx: int) -> object:
            raise RuntimeError("no cuda")

        monkeypatch.setattr(torch.cuda, "get_device_properties", _boom)
        assert deltanet._cuda_shared_memory_per_block(torch.device("cuda", 1)) == 0
    finally:
        deltanet._CUDA_SHARED_MEM_CACHE = orig_shmem_cache

    # 3. _resolve_tc_dtype under fp32 autocast falls through to input dtype check.
    q_f32 = torch.randn(1, 2, 4, 8, dtype=torch.float32)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda _dev=None: True)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda _dev=None: torch.float32)
    assert deltanet._resolve_tc_dtype(q_f32, q_f32) == ("cpu", torch.float32)
    monkeypatch.undo()

    # 4. _block_unitriangular_inv c <= 1 and _chunked_wy_deltanet_scan seq_len == 0.
    eye1 = deltanet._block_unitriangular_inv(torch.zeros(1, 1, 1))
    assert torch.equal(eye1, torch.ones(1, 1, 1))
    empty_out = deltanet._chunked_wy_deltanet_scan(
        torch.empty(1, 2, 0, 4),
        torch.empty(1, 2, 0, 4),
        torch.empty(1, 2, 0, 4),
        torch.empty(1, 2, 0),
        torch.empty(1, 2, 0),
        chunk_size=4,
    )
    assert empty_out.shape == (1, 2, 0, 4)

    # 5. Constructor divisibility validation.
    with pytest.raises(ValueError, match="divisible by n_heads"):
        deltanet.ChunkedGatedDeltaNet(d_model=10, n_heads=4)

    # 6. Compiled prep / finish_output / scan dispatch branches.
    layer = deltanet.ChunkedGatedDeltaNet(d_model=16, n_heads=2, chunk_size=4)
    orig_disabled = deltanet._FLA_RUNTIME_DISABLED
    deltanet._FLA_RUNTIME_DISABLED = True
    layer._compiled_prep = layer._prep_impl
    layer._compiled_finish_output = layer._finish_output_impl
    layer._compiled_scan = deltanet._chunked_wy_deltanet_scan
    try:
        x_c = torch.randn(2, 6, 16)
        out_c = layer(x_c, valid_mask=torch.ones(2, 6, dtype=torch.bool))
        assert out_c.shape == (2, 6, 16)
    finally:
        deltanet._FLA_RUNTIME_DISABLED = orig_disabled
        layer._compiled_prep = None
        layer._compiled_finish_output = None
        layer._compiled_scan = None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA + fla-core")
def test_deltanet_cuda_fla_fp16_dh32_fwd_bwd_parity() -> None:
    """Verify unmocked fla-core fp16 Dh=32 fwd+bwd matches chunked WY on CUDA."""
    if deltanet._get_fla_gated_delta_rule() is None:
        pytest.skip("fla-core is not installed")
    torch.manual_seed(0)
    shape = (2, 4, 64, 32)
    q = torch.randn(shape, device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.nn.functional.normalize(
        torch.randn(shape, device="cuda", dtype=torch.float32), dim=-1
    ).to(torch.float16)
    k.requires_grad_(True)
    v = torch.randn(shape, device="cuda", dtype=torch.float16, requires_grad=True)
    la = -torch.rand((2, 4, 64), device="cuda", dtype=torch.float32) * 0.1
    la.requires_grad_(True)
    be = torch.rand((2, 4, 64), device="cuda", dtype=torch.float32)
    be.requires_grad_(True)

    enabled, tc_dtype = deltanet._supports_fla_deltanet(q, v)
    assert enabled is True
    assert tc_dtype == torch.float16
    out_fla = deltanet._run_fla_deltanet_scan(q, k, v, la, be, tc_dtype)
    grad_out = torch.randn_like(out_fla)
    out_fla.backward(grad_out)
    grads_fla = [
        t.grad.detach().clone() for t in (q, k, v, la, be) if t.grad is not None
    ]
    assert len(grads_fla) == 5
    for t in (q, k, v, la, be):
        t.grad = None

    out_wy = deltanet._chunked_wy_deltanet_scan(q, k, v, la, be, chunk_size=32)
    out_wy.backward(grad_out)
    grads_wy = [
        t.grad.detach().clone() for t in (q, k, v, la, be) if t.grad is not None
    ]
    assert (out_fla.detach() - out_wy.detach()).abs().max().item() < 5e-3
    for gf, gw in zip(grads_fla, grads_wy, strict=True):
        assert (gf - gw).abs().max().item() < 1e-2


def test_deltanet_blhd_fla_fast_path_parity_and_fallback() -> None:
    """Verify blhd fla fast-path skips copies/transposes, matches WY, and falls back."""
    torch.manual_seed(7)
    b, seq_len, d_model, n_heads, chunk_size = 2, 16, 64, 4, 8
    head_dim = d_model // n_heads
    assert head_dim == 16

    # _as_fla_tensor avoids copies/casts when dtype and contiguity already match.
    t_match = torch.randn(b, seq_len, n_heads, head_dim, dtype=torch.bfloat16)
    t_same = deltanet._as_fla_tensor(t_match, torch.bfloat16)
    assert t_same.data_ptr() == t_match.data_ptr()
    t_noncontig = t_match.transpose(1, 2)
    t_contig = deltanet._as_fla_tensor(t_noncontig, torch.bfloat16)
    assert t_contig.is_contiguous() and t_contig.data_ptr() != t_noncontig.data_ptr()
    t_cast = deltanet._as_fla_tensor(t_match, torch.float32)
    assert t_cast.dtype == torch.float32

    seen: list[dict[str, object]] = []

    class _ExactWyBlhdFla:
        @staticmethod
        def chunk_gated_delta_rule(
            qt: torch.Tensor,
            kt: torch.Tensor,
            vt: torch.Tensor,
            *,
            g: torch.Tensor,
            beta: torch.Tensor,
            scale: float | None = None,
        ) -> tuple[torch.Tensor, None]:
            assert scale == 1.0
            seen.append(
                {
                    "q_shape": tuple(qt.shape),
                    "q_dtype": qt.dtype,
                    "g_dtype": g.dtype,
                    "b_dtype": beta.dtype,
                    "q_ptr": qt.data_ptr(),
                    "k_ptr": kt.data_ptr(),
                    "v_ptr": vt.data_ptr(),
                    "g_ptr": g.data_ptr(),
                    "b_ptr": beta.data_ptr(),
                }
            )
            out_bhld = deltanet._chunked_wy_deltanet_scan(
                qt.transpose(1, 2),
                kt.transpose(1, 2),
                vt.transpose(1, 2),
                g.transpose(1, 2),
                beta.transpose(1, 2),
                chunk_size=chunk_size,
            )
            out_blhd = out_bhld.transpose(1, 2).contiguous().to(qt.dtype)
            seen[-1]["out_ptr"] = out_blhd.data_ptr()
            return out_blhd, None

    tc_dtype_cell = [torch.bfloat16]
    orig_fla = deltanet._fla_gated_delta_rule
    orig_disabled = deltanet._FLA_RUNTIME_DISABLED
    orig_resolve_tc = deltanet._resolve_tc_dtype
    orig_shmem = deltanet._cuda_shared_memory_per_block
    deltanet._fla_gated_delta_rule = _ExactWyBlhdFla
    deltanet._FLA_RUNTIME_DISABLED = False
    deltanet._resolve_tc_dtype = lambda _q, _v: ("cuda", tc_dtype_cell[0])
    deltanet._cuda_shared_memory_per_block = lambda _d: 101376
    try:
        # Direct _run_fla_deltanet_scan(blhd=True): zero copy on inputs AND output.
        q_blhd = torch.randn(b, seq_len, n_heads, head_dim, dtype=torch.bfloat16)
        k_blhd = torch.randn(b, seq_len, n_heads, head_dim, dtype=torch.bfloat16)
        v_blhd = torch.randn(b, seq_len, n_heads, head_dim, dtype=torch.bfloat16)
        g_blhd = -torch.rand(b, seq_len, n_heads, dtype=torch.float32) * 0.1
        b_blhd = torch.rand(b, seq_len, n_heads, dtype=torch.float32)
        out_direct = deltanet._run_fla_deltanet_scan(
            q_blhd, k_blhd, v_blhd, g_blhd, b_blhd, torch.bfloat16, blhd=True
        )
        assert out_direct.dtype == torch.bfloat16
        assert out_direct.shape == (b, seq_len, n_heads, head_dim)
        assert seen[-1]["q_ptr"] == q_blhd.data_ptr()
        assert seen[-1]["k_ptr"] == k_blhd.data_ptr()
        assert seen[-1]["v_ptr"] == v_blhd.data_ptr()
        assert seen[-1]["g_ptr"] == g_blhd.data_ptr()
        assert seen[-1]["b_ptr"] == b_blhd.data_ptr()
        assert seen[-1]["out_ptr"] == out_direct.data_ptr()

        # _supports_fla_deltanet(..., blhd=True) checks dim 1 (seq_len), not dim 2 (n_heads).
        q_len1 = q_blhd[:, :1, :, :]
        assert deltanet._supports_fla_deltanet(q_len1, q_len1, blhd=True)[0] is False
        assert deltanet._supports_fla_deltanet(q_blhd, v_blhd, blhd=True) == (
            True,
            torch.bfloat16,
        )
        assert deltanet._can_use_fla_for_input(
            torch.randn(b, seq_len, d_model), head_dim
        ) == (
            True,
            torch.bfloat16,
        )
        assert (
            deltanet._can_use_fla_for_input(torch.randn(b, 1, d_model), head_dim)[0]
            is False
        )

        # Full ChunkedGatedDeltaNet forward parity: blhd fla vs bhld WY (with valid_mask).
        layer = deltanet.ChunkedGatedDeltaNet(
            d_model=d_model, n_heads=n_heads, chunk_size=chunk_size, dropout=0.0
        ).to(dtype=torch.bfloat16)
        x = torch.randn(b, seq_len, d_model, dtype=torch.bfloat16)
        vm = torch.ones(b, seq_len, dtype=torch.bool)
        vm[0, -3:] = False

        seen.clear()
        y_fla = layer(x, valid_mask=vm)
        assert len(seen) == 1
        assert seen[0]["q_shape"] == (b, seq_len, n_heads, head_dim)
        assert seen[0]["q_dtype"] == torch.bfloat16
        assert seen[0]["g_dtype"] == torch.float32
        assert seen[0]["b_dtype"] == torch.float32

        deltanet._FLA_RUNTIME_DISABLED = True
        y_wy = layer(x, valid_mask=vm)
        torch.testing.assert_close(y_fla, y_wy, atol=2e-2, rtol=2e-2)

        # Exercise real torch.compile(..., backend="eager") hooks + fp32 x under
        # bf16 tc_dtype (v.dtype != tc_dtype) and backward gradient parity vs WY.
        deltanet._FLA_RUNTIME_DISABLED = False
        layer_f32 = deltanet.ChunkedGatedDeltaNet(
            d_model=d_model, n_heads=n_heads, chunk_size=chunk_size, dropout=0.0
        )
        layer_f32._compiled_prep = torch.compile(layer_f32._prep_impl, backend="eager")
        layer_f32._compiled_finish_output = torch.compile(
            layer_f32._finish_output_impl, backend="eager"
        )
        x_f32_fla = torch.randn(
            b, seq_len, d_model, dtype=torch.float32, requires_grad=True
        )
        y_f32_fla = layer_f32(x_f32_fla, valid_mask=vm)
        y_f32_fla.square().sum().backward()
        g_x_f32_fla = x_f32_fla.grad.detach().clone()
        g_o_f32_fla = layer_f32.out_proj.weight.grad.detach().clone()

        deltanet._FLA_RUNTIME_DISABLED = True
        layer_f32.zero_grad(set_to_none=True)
        x_f32_wy = x_f32_fla.detach().clone().requires_grad_(True)
        y_f32_wy = layer_f32(x_f32_wy, valid_mask=vm)
        y_f32_wy.square().sum().backward()
        torch.testing.assert_close(y_f32_fla, y_f32_wy, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(g_x_f32_fla, x_f32_wy.grad, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(
            g_o_f32_fla, layer_f32.out_proj.weight.grad, atol=5e-2, rtol=5e-2
        )
        layer_f32._compiled_prep = None
        layer_f32._compiled_finish_output = None
        # Eager blhd check for fp32 x -> bf16 tc_dtype (covers v.to(tc_dtype) cast).
        deltanet._FLA_RUNTIME_DISABLED = False
        y_f32_eager = layer_f32(x_f32_fla.detach(), valid_mask=vm)
        torch.testing.assert_close(
            y_f32_eager, y_f32_fla.detach(), atol=1e-5, rtol=1e-5
        )

        # Native bf16 x backward gradient parity (blhd fla vs bhld WY).
        layer.zero_grad(set_to_none=True)
        x_bf_fla = x.detach().clone().requires_grad_(True)
        y_bf_fla = layer(x_bf_fla, valid_mask=vm)
        y_bf_fla.square().sum().backward()
        g_x_bf_fla = x_bf_fla.grad.detach().clone()
        g_o_bf_fla = layer.out_proj.weight.grad.detach().clone()
        deltanet._FLA_RUNTIME_DISABLED = True
        layer.zero_grad(set_to_none=True)
        x_bf_wy = x.detach().clone().requires_grad_(True)
        y_bf_wy = layer(x_bf_wy, valid_mask=vm)
        y_bf_wy.square().sum().backward()
        torch.testing.assert_close(g_x_bf_fla, x_bf_wy.grad, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(
            g_o_bf_fla, layer.out_proj.weight.grad, atol=5e-2, rtol=5e-2
        )

        # Non-nn.Linear projections in blhd mode match exact WY.
        deltanet._FLA_RUNTIME_DISABLED = False
        layer_wrap = deltanet.ChunkedGatedDeltaNet(
            d_model=d_model, n_heads=n_heads, chunk_size=chunk_size, dropout=0.0
        ).to(dtype=torch.bfloat16)
        for attr in ("q_proj", "k_proj", "v_proj", "a_proj", "b_proj"):
            lin = getattr(layer_wrap, attr)
            setattr(layer_wrap, attr, torch.nn.Sequential(lin))
        seen.clear()
        y_wrap_fla = layer_wrap(x, valid_mask=vm)
        assert len(seen) == 1
        deltanet._FLA_RUNTIME_DISABLED = True
        y_wrap_wy = layer_wrap(x, valid_mask=vm)
        torch.testing.assert_close(y_wrap_fla, y_wrap_wy, atol=2e-2, rtol=2e-2)

        # recurrent=True stays on bhld even when fla is enabled.
        deltanet._FLA_RUNTIME_DISABLED = False
        seen.clear()
        y_rec = layer(x, valid_mask=vm, recurrent=True)
        assert seen == []
        assert y_rec.shape == (b, seq_len, d_model)

        # bidirectional_gated_deltanet_forward uses cat_dim=2 in blhd and matches WY.
        dn_bwd = deltanet.ChunkedGatedDeltaNet(
            d_model=d_model, n_heads=n_heads, chunk_size=chunk_size, dropout=0.0
        ).to(dtype=torch.bfloat16)
        seen.clear()
        yf_fla, yb_fla = deltanet.bidirectional_gated_deltanet_forward(
            layer, dn_bwd, x, valid_mask=vm
        )
        assert len(seen) == 1
        assert seen[0]["q_shape"] == (b, seq_len, 2 * n_heads, head_dim)
        deltanet._FLA_RUNTIME_DISABLED = True
        yf_wy, yb_wy = deltanet.bidirectional_gated_deltanet_forward(
            layer, dn_bwd, x, valid_mask=vm
        )
        torch.testing.assert_close(yf_fla, yf_wy, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(yb_fla, yb_wy, atol=2e-2, rtol=2e-2)

        # RuntimeError on blhd fla path converts cleanly to WY and returns blhd.
        class _RuntimeErrFla:
            @staticmethod
            def chunk_gated_delta_rule(
                *_a: object, **_kw: object
            ) -> tuple[torch.Tensor, None]:
                raise RuntimeError("blhd runtime fail")

        deltanet._FLA_RUNTIME_DISABLED = False
        deltanet._fla_gated_delta_rule = _RuntimeErrFla
        out_fb = layer._run_scan(
            q_blhd,
            k_blhd,
            v_blhd,
            g_blhd,
            b_blhd,
            chunk_size=chunk_size,
            strict_tril_mask=layer._strict_tril_mask,
            causal_tril_mask=layer._causal_tril_mask,
            eye_c=layer._eye_c,
            eye_dh=layer._eye_dh,
            blhd=True,
        )
        assert deltanet._FLA_RUNTIME_DISABLED is True
        assert out_fb.shape == q_blhd.shape
        ref_bhld = deltanet._chunked_wy_deltanet_scan(
            q_blhd.transpose(1, 2),
            k_blhd.transpose(1, 2),
            v_blhd.transpose(1, 2),
            g_blhd.transpose(1, 2),
            b_blhd.transpose(1, 2),
            chunk_size=chunk_size,
        )
        torch.testing.assert_close(out_fb, ref_bhld.transpose(1, 2))
    finally:
        deltanet._fla_gated_delta_rule = orig_fla
        deltanet._FLA_RUNTIME_DISABLED = orig_disabled
        deltanet._resolve_tc_dtype = orig_resolve_tc
        deltanet._cuda_shared_memory_per_block = orig_shmem


def test_fla_custom_op_registration_autograd_and_compile_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fla custom_op fwd/bwd ordering, compile tracing, and capability gate."""
    import builtins
    import types

    monkeypatch.delenv("STEPCOVNET_DISABLE_FLA_DELTANET", raising=False)
    orig_disabled = deltanet._FLA_RUNTIME_DISABLED
    orig_fla = deltanet._fla_gated_delta_rule
    orig_chunk = deltanet._fla_chunk_mod
    orig_op = deltanet._fla_custom_op_fn
    orig_shmem = deltanet._CUDA_SHARED_MEM_CACHE
    orig_probe = deltanet._FLA_COMPILED_PROBE_CACHE
    orig_supports = deltanet._supports_fla_deltanet
    orig_can_input = deltanet._can_use_fla_for_input
    orig_import = builtins.__import__
    orig_import_module = deltanet.importlib.import_module

    try:
        deltanet._FLA_RUNTIME_DISABLED = False

        # 1. _get_fla_chunk_mod handles ImportError, incomplete, and bad-signature modules.
        def _missing_chunk(name: str, *a: object, **kw: object) -> object:
            if name == "fla.ops.gated_delta_rule.chunk":
                raise ImportError("no chunk")
            return orig_import(name, *a, **kw)  # type: ignore[arg-type]

        deltanet._fla_chunk_mod = deltanet._FLA_UNRESOLVED
        monkeypatch.setattr(builtins, "__import__", _missing_chunk)
        assert deltanet._get_fla_chunk_mod() is None
        assert deltanet._get_fla_chunk_mod() is None

        incomplete = types.SimpleNamespace(chunk_gated_delta_rule_fwd=object())
        deltanet._fla_chunk_mod = deltanet._FLA_UNRESOLVED
        monkeypatch.setattr(
            deltanet.importlib,
            "import_module",
            lambda name: (
                incomplete
                if name == "fla.ops.gated_delta_rule.chunk"
                else orig_import_module(name)
            ),
        )
        assert deltanet._get_fla_chunk_mod() is None

        bad_sig = types.SimpleNamespace(
            chunk_gated_delta_rule_fwd=lambda q, k: (q, k),
            chunk_gated_delta_rule_bwd=lambda q, k: (q, k),
        )
        deltanet._fla_chunk_mod = deltanet._FLA_UNRESOLVED
        monkeypatch.setattr(
            deltanet.importlib,
            "import_module",
            lambda name: (
                bad_sig
                if name == "fla.ops.gated_delta_rule.chunk"
                else orig_import_module(name)
            ),
        )
        assert deltanet._get_fla_chunk_mod() is None
        assert deltanet._has_required_params(42, frozenset({"q"})) is False

        # 2. Fake chunk module returning exact 9-tuple fwd and 8-tuple bwd (db, dg order).
        fwd_calls: list[int] = []
        bwd_calls: list[int] = []

        def _fake_chunk_fwd(
            *,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            scale: float,
            initial_state: object,
            output_final_state: bool,
            chunk_size: int,
        ) -> tuple[object, ...]:
            del scale, initial_state, output_final_state
            fwd_calls.append(chunk_size)
            o = (
                q
                + 2.0 * k
                + 3.0 * v
                + g.unsqueeze(-1).to(v.dtype)
                + beta.unsqueeze(-1).to(v.dtype)
            )
            mat_a = torch.zeros(
                (q.shape[0], q.shape[1], q.shape[2], chunk_size), dtype=torch.float32
            )
            return (g.float().clone(), o, mat_a, None, None, g, None, None, None)

        def _fake_chunk_bwd(
            *,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            A: torch.Tensor,  # noqa: N803
            scale: float,
            initial_state: object,
            do: torch.Tensor,
            dht: object,
            chunk_size: int,
        ) -> tuple[object, ...]:
            del scale, initial_state, dht
            bwd_calls.append(chunk_size)
            assert A.dtype == q.dtype
            dq = do.clone()
            dk = do * 2.0
            dv = do * 3.0
            # Return order matches fla-core: (dq, dk, dv, db, dg, dh0, dA_log, ddt_bias).
            db = do.sum(dim=-1).to(beta.dtype) * 5.0
            dg = do.sum(dim=-1).to(g.dtype) * 7.0
            return (dq, dk, dv, db, dg, None, None, None)

        fake_chunk = types.SimpleNamespace(
            chunk_gated_delta_rule_fwd=_fake_chunk_fwd,
            chunk_gated_delta_rule_bwd=_fake_chunk_bwd,
        )
        deltanet._fla_chunk_mod = deltanet._FLA_UNRESOLVED
        monkeypatch.setattr(
            deltanet.importlib,
            "import_module",
            lambda name: (
                fake_chunk
                if name == "fla.ops.gated_delta_rule.chunk"
                else orig_import_module(name)
            ),
        )
        assert deltanet._get_fla_chunk_mod() is fake_chunk

        # When chunk_mod is None, _get_fla_custom_op caches None.
        deltanet._fla_custom_op_fn = deltanet._FLA_UNRESOLVED
        deltanet._fla_chunk_mod = None
        assert deltanet._get_fla_custom_op() is None
        assert deltanet._get_fla_custom_op() is None

        # Register real custom_op backed by fake_chunk and exercise eager + compiled autograd.
        deltanet._fla_chunk_mod = fake_chunk
        deltanet._fla_custom_op_fn = deltanet._FLA_UNRESOLVED
        custom_op = deltanet._get_fla_custom_op()
        assert custom_op is not None
        deltanet._fla_custom_op_fn = deltanet._FLA_UNRESOLVED
        reused_op = deltanet._get_fla_custom_op()
        assert reused_op is not None

        q = torch.randn((1, 8, 2, 16), dtype=torch.float32, requires_grad=True)
        k = torch.randn((1, 8, 2, 16), dtype=torch.float32, requires_grad=True)
        v = torch.randn((1, 8, 2, 16), dtype=torch.float32, requires_grad=True)
        g = torch.randn((1, 8, 2), dtype=torch.float32, requires_grad=True)
        beta = torch.randn((1, 8, 2), dtype=torch.float32, requires_grad=True)
        o, mat_a, g_out = custom_op(q, k, v, g, beta)
        assert mat_a.dtype == q.dtype and mat_a.shape == (
            1,
            8,
            2,
            deltanet._FLA_CHUNK_SIZE,
        )
        assert g_out.dtype == torch.float32
        grads_none = torch.autograd.grad(
            g_out.sum(), (q, k, v, g, beta), allow_unused=True, retain_graph=True
        )
        assert all(gn is None for gn in grads_none)
        grad_o = torch.ones_like(o)
        dq, dk, dv, dg, db = torch.autograd.grad(
            o, (q, k, v, g, beta), grad_outputs=grad_o
        )
        torch.testing.assert_close(dq, grad_o)
        torch.testing.assert_close(dk, grad_o * 2.0)
        torch.testing.assert_close(dv, grad_o * 3.0)
        torch.testing.assert_close(dg, grad_o.sum(dim=-1) * 7.0)
        torch.testing.assert_close(db, grad_o.sum(dim=-1) * 5.0)
        assert fwd_calls[-1] == deltanet._FLA_CHUNK_SIZE
        assert bwd_calls[-1] == deltanet._FLA_CHUNK_SIZE

        # Trace through torch.compile(backend="aot_eager") with mixed bf16/fp32 inputs
        # AND verify single-graph (0 graph breaks) whole-block AdaLNZeroBiDeltaBlock compile.
        fake_fla_mod = types.SimpleNamespace(__name__="fla.ops.gated_delta_rule")
        try:
            torch._dynamo.reset()
            compiled_op = torch.compile(
                lambda qq, kk, vv, gg, bb: custom_op(qq, kk, vv, gg, bb)[0],
                backend="aot_eager",
            )
            o_comp = compiled_op(q, k, v, g, beta)
            o_comp.sum().backward()
            torch.testing.assert_close(o_comp.detach(), o.detach())

            q_bf = q.detach().to(torch.bfloat16).requires_grad_(True)
            k_bf = k.detach().to(torch.bfloat16).requires_grad_(True)
            v_bf = v.detach().to(torch.bfloat16).requires_grad_(True)
            g_fp = g.detach().float().requires_grad_(True)
            b_fp = beta.detach().float().requires_grad_(True)
            o_bf, a_bf, g_bf = custom_op(q_bf, k_bf, v_bf, g_fp, b_fp)
            assert o_bf.dtype == torch.bfloat16
            assert a_bf.dtype == torch.bfloat16
            assert g_bf.dtype == torch.float32
            o_bf.float().sum().backward()
            assert q_bf.grad is not None and g_fp.grad is not None

            from stepcovnet.stage1.models.families import conformer_blocks

            blk = conformer_blocks.AdaLNZeroBiDeltaBlock(
                d_model=32, n_heads=2, cond_dim=32, chunk_size=16, dropout=0.0
            )
            deltanet._fla_gated_delta_rule = fake_fla_mod
            deltanet._can_use_fla_for_input = lambda _x, _dh: (True, torch.bfloat16)  # type: ignore[assignment]
            deltanet._supports_fla_deltanet = lambda _q, _v, *, blhd=False: (
                True,
                torch.bfloat16,
            )  # type: ignore[assignment]
            torch._dynamo.reset()
            exp_res = torch._dynamo.explain(blk)(
                torch.randn(2, 16, 32),
                torch.randn(2, 32),
                valid_mask=torch.ones(2, 16, dtype=torch.bool),
                attn_mask=torch.zeros(2, 1, 16, 16),
            )
            assert exp_res.graph_count == 1
            assert exp_res.graph_break_count == 0

            # When _disable_compiled_wy_fallback is armed (Stage-1 whole-block compile)
            # and fla is disabled, Dynamo must graph-break to eager WY instead of tracing WY.
            blk.delta_fwd._disable_compiled_wy_fallback = True
            blk.delta_bwd._disable_compiled_wy_fallback = True
            deltanet._can_use_fla_for_input = lambda _x, _dh: (False, torch.float32)  # type: ignore[assignment]
            deltanet._supports_fla_deltanet = lambda _q, _v, *, blhd=False: (
                False,
                torch.float32,
            )  # type: ignore[assignment]
            torch._dynamo.reset()
            exp_wy_guard = torch._dynamo.explain(blk)(
                torch.randn(2, 16, 32),
                torch.randn(2, 32),
                valid_mask=torch.ones(2, 16, dtype=torch.bool),
                attn_mask=torch.zeros(2, 1, 16, 16),
            )
            assert exp_wy_guard.graph_break_count >= 1
        finally:
            deltanet._supports_fla_deltanet = orig_supports
            deltanet._can_use_fla_for_input = orig_can_input
            torch._dynamo.reset()

        # 3. _run_fla_deltanet_scan dispatches via custom_op when fla_mod is real module.
        deltanet._fla_gated_delta_rule = fake_fla_mod
        out_scan = deltanet._run_fla_deltanet_scan(
            torch.randn(1, 2, 8, 16),
            torch.randn(1, 2, 8, 16),
            torch.randn(1, 2, 8, 16),
            torch.zeros(1, 2, 8),
            torch.ones(1, 2, 8),
            torch.float32,
        )
        assert out_scan.shape == (1, 2, 8, 16)
        out_scan_blhd = deltanet._run_fla_deltanet_scan(
            torch.randn(1, 8, 2, 16),
            torch.randn(1, 8, 2, 16),
            torch.randn(1, 8, 2, 16),
            torch.zeros(1, 8, 2),
            torch.ones(1, 8, 2),
            torch.float32,
            blhd=True,
        )
        assert out_scan_blhd.shape == (1, 8, 2, 16)

        # 3b. _probe_fla_custom_op_once caches success, catches Triton/RuntimeError fallback,
        # and propagates unrelated programmer errors.
        deltanet._FLA_COMPILED_PROBE_CACHE = {}
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        cpu_dev = torch.device("cpu")
        assert (
            deltanet._probe_fla_custom_op_once(cpu_dev, 16, torch.float32, custom_op)
            is True
        )
        assert (
            deltanet._probe_fla_custom_op_once(cpu_dev, 16, torch.float32, custom_op)
            is True
        )

        deltanet._FLA_COMPILED_PROBE_CACHE = {}

        def _boom_rt(*_a: object) -> object:
            raise RuntimeError("triton shared memory overflow")

        assert (
            deltanet._probe_fla_custom_op_once(cpu_dev, 16, torch.float32, _boom_rt)
            is False
        )
        assert deltanet._FLA_RUNTIME_DISABLED is True
        deltanet._FLA_RUNTIME_DISABLED = False
        deltanet._FLA_COMPILED_PROBE_CACHE = {}

        def _boom_val(*_a: object) -> object:
            raise ValueError("unexpected bug")

        with pytest.raises(ValueError, match="unexpected bug"):
            deltanet._probe_fla_custom_op_once(cpu_dev, 16, torch.float32, _boom_val)

        # 4. can_compile_bidelta_block_with_fla covers every guard branch.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        deltanet._FLA_COMPILED_PROBE_CACHE = {}
        cuda0 = torch.device("cuda", 0)
        deltanet._CUDA_SHARED_MEM_CACHE = {0: 101376}
        assert (
            deltanet.can_compile_bidelta_block_with_fla(
                cuda0, 32, amp_dtype=torch.bfloat16, auto_resolve_amp=False
            )
            is True
        )
        assert (
            deltanet.can_compile_bidelta_block_with_fla(
                torch.device("cpu"), 32, amp_dtype=torch.bfloat16
            )
            is False
        )
        assert (
            deltanet.can_compile_bidelta_block_with_fla(
                cuda0, 14, amp_dtype=torch.bfloat16
            )
            is False
        )
        assert (
            deltanet.can_compile_bidelta_block_with_fla(
                cuda0, 18, amp_dtype=None, auto_resolve_amp=False
            )
            is False
        )
        monkeypatch.setattr(
            deltanet.runtime, "resolve_amp_dtype", lambda _p, _d: torch.bfloat16
        )
        assert deltanet.can_compile_bidelta_block_with_fla(cuda0, 32) is True
        deltanet._CUDA_SHARED_MEM_CACHE = {0: 49152}
        assert (
            deltanet.can_compile_bidelta_block_with_fla(
                cuda0, 32, amp_dtype=torch.bfloat16
            )
            is False
        )
        deltanet._CUDA_SHARED_MEM_CACHE = {0: 101376}
        deltanet._fla_gated_delta_rule = None
        assert (
            deltanet.can_compile_bidelta_block_with_fla(
                cuda0, 32, amp_dtype=torch.bfloat16
            )
            is False
        )
        deltanet._fla_gated_delta_rule = fake_fla_mod
        deltanet._fla_custom_op_fn = None
        assert (
            deltanet.can_compile_bidelta_block_with_fla(
                cuda0, 32, amp_dtype=torch.bfloat16
            )
            is False
        )
        monkeypatch.setenv("STEPCOVNET_DISABLE_FLA_DELTANET", "1")
        assert (
            deltanet.can_compile_bidelta_block_with_fla(
                cuda0, 32, amp_dtype=torch.bfloat16
            )
            is False
        )
    finally:
        deltanet._FLA_RUNTIME_DISABLED = orig_disabled
        deltanet._fla_gated_delta_rule = orig_fla
        deltanet._fla_chunk_mod = orig_chunk
        deltanet._fla_custom_op_fn = orig_op
        deltanet._CUDA_SHARED_MEM_CACHE = orig_shmem
        deltanet._FLA_COMPILED_PROBE_CACHE = orig_probe
        deltanet._supports_fla_deltanet = orig_supports
        deltanet._can_use_fla_for_input = orig_can_input
