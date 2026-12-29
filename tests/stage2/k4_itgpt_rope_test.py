from __future__ import annotations

import torch

from stepcovnet.stage2.models.families import k4_itgpt_rope


def test_public_all_exports_only() -> None:
    """``k4_itgpt_rope.__all__`` exports public symbols only."""
    assert k4_itgpt_rope.__all__
    assert all(not s.startswith("_") for s in k4_itgpt_rope.__all__)
    for sym in k4_itgpt_rope.__all__:
        assert hasattr(k4_itgpt_rope, sym), sym


def test_rope_primitives_and_static_kv_step_parity() -> None:
    """Full-sequence RoPE causal attention matches incremental static KV step output."""
    torch.manual_seed(0)
    ln = k4_itgpt_rope.Bf16SafeLayerNorm(16)
    x_bf = torch.randn(2, 4, 16)
    assert ln(x_bf).dtype == x_bf.dtype

    attn = k4_itgpt_rope.K4RoPECausalSelfAttention(16, 4, dropout=0.0).eval()
    assert (
        k4_itgpt_rope.build_rope_cos_sin(0, attn.inv_freq, torch.device("cpu")) is None
    )
    cs = k4_itgpt_rope.build_rope_cos_sin(5, attn.inv_freq, torch.device("cpu"))
    assert cs is not None

    x = torch.randn(2, 5, 16)
    full_out = attn(x, rope_cos_sin=cs)
    kv_buf = attn.init_static_kv(2, 5, device=x.device, dtype=x.dtype)
    step_outs = []
    for t in range(5):
        y_t, kv_buf = attn.forward_step(x[:, t : t + 1], kv_buf, pos_idx=t)
        step_outs.append(y_t)
    cat_out = torch.cat(step_outs, dim=1)
    assert torch.allclose(full_out, cat_out, atol=1e-5, rtol=1e-5)

    # Precomputed slot_idx / kv_valid_mask path matches default static_kv_step_attention.
    kv_shared = attn.init_static_kv(2, 5, device=x.device, dtype=x.dtype)
    step_shared = []
    step_of_slot = kv_shared["step_of_slot"]
    cap = 5
    for t in range(5):
        pos_t = torch.tensor(t, device=x.device, dtype=torch.long)
        slot_idx = (pos_t % cap).view(1)
        step_of_slot.index_copy_(0, slot_idx, pos_t.view(1))
        vm = (
            (step_of_slot >= 0)
            & (step_of_slot <= pos_t)
            & (step_of_slot > (pos_t - cap))
        )
        y_t, kv_shared = attn.forward_step(
            x[:, t : t + 1], kv_shared, pos_idx=t, slot_idx=slot_idx, kv_valid_mask=vm
        )
        step_shared.append(y_t)
    assert torch.equal(cat_out, torch.cat(step_shared, dim=1))


def test_rope_cuda_fp16_layernorm_empty_and_valid_mask_branches() -> None:
    """Cover simulated CUDA fp16 LayerNorm, empty inv_freq, validation, empty seq, valid_mask."""
    import pytest

    class _FakeCudaTagTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:  # type: ignore[override]
            return torch.device("cuda", 0)

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            del types
            raw_args = tuple(
                a.as_subclass(torch.Tensor) if isinstance(a, cls) else a for a in args
            )
            raw_kw = {
                k: (v.as_subclass(torch.Tensor) if isinstance(v, cls) else v)
                for k, v in (kwargs or {}).items()
            }
            return func(*raw_args, **raw_kw)

    ln_f16 = k4_itgpt_rope.Bf16SafeLayerNorm(8).half()
    x_f16 = torch.randn(1, 2, 8, dtype=torch.float16)
    y_f16 = ln_f16(x_f16.as_subclass(_FakeCudaTagTensor))
    assert y_f16.dtype == torch.float16
    assert torch.isfinite(y_f16).all()

    empty_inv = torch.empty(0)
    x_noop = torch.randn(1, 2, 3, 4)
    assert torch.equal(k4_itgpt_rope.apply_rope(x_noop, empty_inv), x_noop)
    assert torch.equal(k4_itgpt_rope.apply_rope_at_pos(x_noop, empty_inv, 0), x_noop)

    with pytest.raises(ValueError, match="divisible by n_heads"):
        k4_itgpt_rope.K4RoPECausalSelfAttention(10, 4)

    attn = k4_itgpt_rope.K4RoPECausalSelfAttention(16, 4, dropout=0.0).eval()
    x4_empty = torch.empty(2, 0, 4, 16)
    assert attn(x4_empty).shape == (2, 0, 4, 16)
    x3_empty = torch.empty(2, 0, 16)
    assert attn(x3_empty).shape == (2, 0, 16)

    vm = torch.tensor([[True, True, False], [True, False, False]])
    x4 = torch.randn(2, 3, 4, 16)
    assert attn(x4, valid_mask=vm).shape == (2, 3, 4, 16)
    x3 = torch.randn(2, 3, 16)
    assert attn(x3, valid_mask=vm).shape == (2, 3, 16)


def test_rope_native_dtype_parity_and_mismatched_cos_sin() -> None:
    """Verify fp32-trig/native-dtype RoPE matches fp32 reference within ULP bounds."""
    torch.manual_seed(5)
    attn = k4_itgpt_rope.K4RoPECausalSelfAttention(16, 4, dropout=0.0).eval()
    inv_freq = attn.inv_freq
    rot_pairs = int(inv_freq.numel())
    seq_len = 6

    cs_f32 = k4_itgpt_rope.build_rope_cos_sin(seq_len, inv_freq, torch.device("cpu"))
    assert cs_f32 is not None
    assert cs_f32[0].dtype == torch.float32 and cs_f32[1].dtype == torch.float32

    for target_dt, tol in ((torch.bfloat16, 2e-2), (torch.float16, 3e-3)):
        cs_dt = k4_itgpt_rope.build_rope_cos_sin(
            seq_len, inv_freq, torch.device("cpu"), dtype=target_dt
        )
        assert cs_dt is not None
        assert cs_dt[0].dtype == target_dt and cs_dt[1].dtype == target_dt
        assert torch.equal(cs_dt[0], cs_f32[0].to(target_dt))
        assert torch.equal(cs_dt[1], cs_f32[1].to(target_dt))

        x_f32 = torch.randn(2, 4, seq_len, 4, dtype=torch.float32)
        x_dt = x_f32.to(target_dt)
        ref = k4_itgpt_rope.apply_rope(x_f32, inv_freq, rope_cos_sin=cs_f32)
        got = k4_itgpt_rope.apply_rope(x_dt, inv_freq, rope_cos_sin=cs_dt)
        assert got.dtype == target_dt
        torch.testing.assert_close(got.float(), ref, atol=tol, rtol=tol)

        # apply_rope / apply_rope_at_pos without precomputed cos/sin.
        got_nc = k4_itgpt_rope.apply_rope(x_dt, inv_freq)
        assert got_nc.dtype == target_dt
        torch.testing.assert_close(got_nc.float(), ref, atol=tol, rtol=tol)
        ref_pos = k4_itgpt_rope.apply_rope_at_pos(x_f32[:, :, 3:4], inv_freq, 3)
        got_pos = k4_itgpt_rope.apply_rope_at_pos(x_dt[:, :, 3:4], inv_freq, 3)
        assert got_pos.dtype == target_dt
        torch.testing.assert_close(got_pos.float(), ref_pos, atol=tol, rtol=tol)

    # Mismatched cos/sin dtypes (both directions) and partial rot_dim.
    x_bf = torch.randn(1, 2, seq_len, rot_pairs * 2 + 2, dtype=torch.bfloat16)
    out_mix_a = k4_itgpt_rope._rotate_with_cos_sin(
        x_bf, cs_f32[0].to(torch.bfloat16), cs_f32[1], rot_pairs
    )
    out_mix_b = k4_itgpt_rope._rotate_with_cos_sin(
        x_bf, cs_f32[0], cs_f32[1].to(torch.bfloat16), rot_pairs
    )
    assert out_mix_a.dtype == torch.bfloat16
    assert out_mix_b.dtype == torch.bfloat16
    assert torch.equal(out_mix_a[..., rot_pairs * 2 :], x_bf[..., rot_pairs * 2 :])
    torch.testing.assert_close(out_mix_a, out_mix_b, atol=0.0, rtol=0.0)

    # K4RoPECausalSelfAttention casts fp32 rope_cos_sin once per block for 3D & 4D.
    attn_bf = (
        k4_itgpt_rope.K4RoPECausalSelfAttention(16, 4, dropout=0.0)
        .to(dtype=torch.bfloat16)
        .eval()
    )
    x4_bf = torch.randn(2, seq_len, 4, 16, dtype=torch.bfloat16)
    x3_bf = torch.randn(2, seq_len, 16, dtype=torch.bfloat16)
    cs_bf = k4_itgpt_rope.build_rope_cos_sin(
        seq_len, inv_freq, torch.device("cpu"), dtype=torch.bfloat16
    )
    y4_cast = attn_bf(x4_bf, rope_cos_sin=cs_f32)
    y4_nat = attn_bf(x4_bf, rope_cos_sin=cs_bf)
    assert y4_cast.dtype == torch.bfloat16
    torch.testing.assert_close(y4_cast, y4_nat, atol=0.0, rtol=0.0)
    y3_cast = attn_bf(x3_bf, rope_cos_sin=cs_f32)
    y3_nat = attn_bf(x3_bf, rope_cos_sin=cs_bf)
    assert y3_cast.dtype == torch.bfloat16
    torch.testing.assert_close(y3_cast, y3_nat, atol=0.0, rtol=0.0)

    # Mixed (cos_bf16, sin_fp32) tuple casts both entries cleanly + backward grads.
    cs_mixed = (cs_bf[0], cs_f32[1])
    x4_mg = x4_bf.detach().clone().requires_grad_(True)
    y4_mix = attn_bf(x4_mg, rope_cos_sin=cs_mixed)
    torch.testing.assert_close(y4_mix, y4_nat, atol=0.0, rtol=0.0)
    y4_mix.float().square().sum().backward()
    assert x4_mg.grad is not None and torch.isfinite(x4_mg.grad).all()
    x3_mg = x3_bf.detach().clone().requires_grad_(True)
    y3_mix = attn_bf(x3_mg, rope_cos_sin=cs_mixed)
    torch.testing.assert_close(y3_mix, y3_nat, atol=0.0, rtol=0.0)
    y3_mix.float().square().sum().backward()
    assert x3_mg.grad is not None and torch.isfinite(x3_mg.grad).all()

    # Autocast bf16 through K4StreamItgptSelectionModel builds bf16 cos/sin once.
    from unittest import mock

    from stepcovnet.stage2 import constants
    from stepcovnet.stage2.models.families import k4_itgpt_model

    mdl = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=6,
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=8,
        d_model=32,
        n_heads=4,
        stream_heads=2,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=0,
        dropout=0.0,
    ).eval()
    seen_dtypes: list[torch.dtype | None] = []
    orig_build = k4_itgpt_rope.build_rope_cos_sin

    def _spy_build(
        sl: int,
        inv: torch.Tensor,
        dev: torch.device,
        *,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        seen_dtypes.append(dtype)
        return orig_build(sl, inv, dev, dtype=dtype)

    toks = torch.full((1, 4), constants.START_TOKEN_ID, dtype=torch.long)
    aux = torch.zeros(1, 4, 6)
    with (
        mock.patch.object(k4_itgpt_model, "build_rope_cos_sin", _spy_build),
        torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16),
    ):
        out_ac = mdl(toks, aux)
    assert seen_dtypes == [torch.bfloat16]
    assert torch.isfinite(out_ac["logits"]).all()

    # Freerun decode under bf16 autocast also produces finite bf16-safe logits.
    from stepcovnet.stage2.models.families import k4_itgpt_freerun

    cache = k4_itgpt_freerun.init_k4_itgpt_freerun_cache(mdl, aux)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_step, _ = k4_itgpt_freerun.forward_k4_itgpt_step(
            mdl, toks[:, :1], aux[:, :1], cache, step_idx=0
        )
    assert torch.isfinite(out_step["logits"]).all()
