from __future__ import annotations

from unittest import mock

import pytest
import torch
from torch.nn import functional as nn_func

from stepcovnet.nn import norms
from stepcovnet.stage1.models.baselines import encoders


def test_unit_rms_norm_zero_negzero_nan_and_dtype() -> None:
    x = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [-0.0, -0.0, -0.0, -0.0],
            [3.0, -4.0, 0.0, 0.0],
            [1.0, float("nan"), 2.0, 3.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    out = norms.unit_rms_norm(x, epsilon=1e-6)
    assert out.dtype == torch.float32
    assert torch.equal(out[0], torch.zeros(4))
    assert torch.equal(out[1], torch.zeros(4))
    assert torch.isnan(out[3]).any()
    (grad_zero,) = torch.autograd.grad(out[:2].sum(), (x,), retain_graph=True)
    assert torch.equal(grad_zero[:2], torch.zeros(2, 4))
    expected = norms.RmsNorm(4, epsilon=1e-6)(x[2:3])
    assert torch.allclose(out[2:3], expected, atol=1e-6)

    out_bf16 = norms.unit_rms_norm(x[:3].detach().to(torch.bfloat16))
    assert out_bf16.dtype == torch.bfloat16
    assert torch.equal(out_bf16[0], torch.zeros(4, dtype=torch.bfloat16))

    compiled_rm = torch.compile(
        norms.RmsNorm(4, epsilon=1e-6), backend="eager", fullgraph=True
    )
    out_comp = compiled_rm(x[2:3].detach())
    assert torch.allclose(out_comp, expected, atol=1e-6)
    with mock.patch.object(
        torch.compiler, "is_compiling", autospec=True, return_value=True
    ):
        out_fb = norms.RmsNorm(4, epsilon=1e-6)(x[2:3].detach())
    assert torch.allclose(out_fb, expected, atol=1e-6)


def test_mert_channel_dropout_bounds_rejected() -> None:
    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="mert_channel_dropout"):
            encoders.ItgptBeatMertEncoder(
                feature_dim=8, d_model=8, mert_channel_dropout=bad
            )


def test_ssl_norm_drop_linear_exact_fwd_and_bwd_parity() -> None:
    torch.manual_seed(7)
    n, f, d_in, d_out = 3, 8, 12, 16
    for ch_drop in (0.0, 0.25):
        for use_time_mask in (False, True):
            for use_bias in (False, True):
                enc = encoders.ItgptBeatMertEncoder(
                    feature_dim=d_in,
                    d_model=d_out,
                    dropout_rate=0.0,
                    mert_time_mask_max_frames=3 if use_time_mask else 0,
                    mert_channel_dropout=ch_drop,
                ).train()
                with torch.no_grad():
                    enc.norm.scale.copy_(torch.randn(d_in) * 0.5 + 1.0)
                w = torch.randn(d_out, d_in, requires_grad=True)
                b = torch.randn(d_out, requires_grad=True) if use_bias else None
                x = torch.randn(n, f, d_in)
                x[0, 1] = 0.0
                x_fast = x.clone().requires_grad_(True)
                x_ref = x.clone().requires_grad_(True)
                tk = (
                    (torch.rand(n, f, 1) > 0.3).to(torch.float32)
                    if use_time_mask
                    else None
                )

                torch.manual_seed(123)
                y_fast = enc._ssl_norm_drop_linear(x_fast, enc.norm, w, b, tk)

                w_ref = w.detach().clone().requires_grad_(True)
                b_ref = (
                    b.detach().clone().requires_grad_(True) if b is not None else None
                )
                norm_ref = norms.RmsNorm(d_in, epsilon=enc.norm.epsilon)
                with torch.no_grad():
                    norm_ref.scale.copy_(enc.norm.scale)
                torch.manual_seed(123)
                h_ref = norm_ref(x_ref)
                if ch_drop > 0.0:
                    kp = 1.0 - ch_drop
                    ck = (torch.rand(n, 1, d_in) < kp).float() / kp
                    h_ref = h_ref * ck
                if tk is not None:
                    h_ref = h_ref * tk
                y_ref = nn_func.linear(h_ref, w_ref, b_ref)

                assert torch.allclose(y_fast, y_ref, atol=1e-5), (
                    f"fwd mismatch ch={ch_drop} tk={use_time_mask} bias={use_bias}: "
                    f"{(y_fast - y_ref).abs().max().item():.2e}"
                )
                gw = torch.randn_like(y_fast)
                params_fast = [x_fast, enc.norm.scale, w] + (
                    [b] if b is not None else []
                )
                params_ref = [x_ref, norm_ref.scale, w_ref] + (
                    [b_ref] if b_ref is not None else []
                )
                gf = torch.autograd.grad((y_fast * gw).sum(), params_fast)
                gr = torch.autograd.grad((y_ref * gw).sum(), params_ref)
                for idx, (g1, g2) in enumerate(zip(gf, gr, strict=True)):
                    assert torch.allclose(g1, g2, atol=1e-4), (
                        f"grad {idx} mismatch ch={ch_drop} tk={use_time_mask} "
                        f"bias={use_bias}: {(g1 - g2).abs().max().item():.2e}"
                    )


def test_ssl_norm_drop_linear_autocast_dtype_and_gradscaler_stability() -> None:
    torch.manual_seed(23)
    d_in, d_out = 64, 128
    enc = encoders.ItgptBeatMertEncoder(
        feature_dim=d_in * 2,
        d_model=d_out,
        dropout_rate=0.0,
        mert_time_mask_max_frames=4,
        mert_channel_dropout=0.25,
        secondary_feature_dim=d_in,
    ).train()
    with torch.no_grad():
        enc.norm.scale.fill_(10.0)
        assert enc.sec_norm is not None
        enc.sec_norm.scale.fill_(10.0)

    # Production combo: fp16 cached SSL inputs under bf16 autocast with time_mask.
    # Regression guard: must keep activations in bf16 (no fp32 promotion) and
    # keep dL/dscale finite even at GradScaler-scale loss multipliers (4096x).
    x_fp16 = torch.randn(4, 24, d_in * 2, dtype=torch.float16)
    drop_dtypes: list[torch.dtype] = []
    handle = enc.drop.register_forward_pre_hook(
        lambda _mod, inp: drop_dtypes.append(inp[0].dtype)
    )
    try:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out_bf16 = enc(x_fp16)
            assert drop_dtypes == [torch.bfloat16]
            scaled_loss = out_bf16.float().square().sum() * 4096.0
    finally:
        handle.remove()
    scaled_loss.backward()
    assert enc.norm.scale.grad is not None
    assert torch.isfinite(enc.norm.scale.grad).all()
    assert enc.sec_norm is not None and enc.sec_norm.scale.grad is not None
    assert torch.isfinite(enc.sec_norm.scale.grad).all()

    # Pure fp16 weights + fp16 inputs: dL/dscale still reduces in fp32 without overflow.
    enc_half = encoders.ItgptBeatMertEncoder(
        feature_dim=d_in,
        d_model=d_out,
        dropout_rate=0.0,
        mert_time_mask_max_frames=4,
        mert_channel_dropout=0.25,
    ).train()
    enc_half.half()
    enc_half.norm.scale.data = enc_half.norm.scale.data.float()
    tk = (torch.rand(4, 24, 1) > 0.3).half()
    y_half = enc_half._ssl_norm_drop_linear(
        x_fp16[..., :d_in],
        enc_half.norm,
        enc_half.proj0.weight,
        enc_half.proj0.bias,
        tk,
    )
    assert y_half.dtype == torch.float16
    assert torch.isfinite(y_half).all()
    (y_half.float().square().sum() * 16.0).backward()
    assert enc_half.norm.scale.grad is not None
    assert torch.isfinite(enc_half.norm.scale.grad).all()

    # Eval mode must not consume RNG state.
    enc.eval()
    rng_before = torch.get_rng_state()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_eval = enc(x_fp16)
    assert torch.equal(rng_before, torch.get_rng_state())
    assert torch.isfinite(out_eval).all()


@pytest.mark.parametrize(("sec_dim", "tert_dim"), [(0, 0), (8, 0), (8, 8)])
def test_ssl_norm_drop_linear_fullgraph_compile(sec_dim: int, tert_dim: int) -> None:
    torch.manual_seed(19)
    tot = 8 + sec_dim + tert_dim
    enc = encoders.ItgptBeatMertEncoder(
        feature_dim=tot,
        d_model=8,
        dropout_rate=0.0,
        mert_time_mask_max_frames=3,
        mert_channel_dropout=0.25,
        secondary_feature_dim=sec_dim,
        tertiary_feature_dim=tert_dim,
    ).train()
    compiled = torch.compile(enc, backend="eager", fullgraph=True)
    x_fp16 = torch.randn(2, 6, tot, dtype=torch.float16)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = compiled(x_fp16)
        loss = out.float().square().mean()
    loss.backward()
    assert torch.isfinite(out).all()
    assert enc.norm.scale.grad is not None
    assert torch.isfinite(enc.norm.scale.grad).all()
    if sec_dim > 0:
        assert enc.sec_norm is not None and enc.sec_norm.scale.grad is not None
        assert torch.isfinite(enc.sec_norm.scale.grad).all()
    if tert_dim > 0:
        assert enc.tert_norm is not None and enc.tert_norm.scale.grad is not None
        assert torch.isfinite(enc.tert_norm.scale.grad).all()
