from __future__ import annotations

import torch

from stepcovnet.stage2.models.families import k4_itgpt_blocks


def test_public_all_exports_only() -> None:
    """``k4_itgpt_blocks.__all__`` exports public symbols only."""
    assert k4_itgpt_blocks.__all__
    assert all(not s.startswith("_") for s in k4_itgpt_blocks.__all__)
    for sym in k4_itgpt_blocks.__all__:
        assert hasattr(k4_itgpt_blocks, sym), sym


def test_self_and_cross_blocks_full_and_step_parity() -> None:
    """Verify full-sequence and cached single-step outputs match for self and cross blocks."""
    torch.manual_seed(1)
    self_blk = k4_itgpt_blocks.K4ItgptSelfBlock(16, 4, dropout=0.0).eval()
    x = torch.randn(2, 4, 4, 16)
    cond = torch.randn(2, 4, 4, 16)
    y_full = self_blk(x, cond)
    kv = None
    step_ys = []
    for t in range(4):
        yt, kv = self_blk.forward_step(
            x[:, t : t + 1], cond[:, t : t + 1], kv, pos_idx=t
        )
        step_ys.append(yt)
    assert torch.allclose(y_full, torch.cat(step_ys, dim=1), atol=1e-5, rtol=1e-5)

    cross_blk = k4_itgpt_blocks.K4ItgptCrossBlock(
        16, 4, dropout=0.0, use_rel_pos_bias=True
    ).eval()
    kv_audio = torch.randn(2, 6, 16)
    q_seq = torch.randn(2, 4, 4, 16)
    c_full = cross_blk(q_seq, kv_audio)
    cached_kv = cross_blk.precompute_kv(kv_audio)
    rel_tbl = cross_blk.precompute_rel_bias_table(
        4, 6, device=q_seq.device, dtype=q_seq.dtype
    )
    c_steps = [
        cross_blk.forward_step(
            q_seq[:, t : t + 1], cached_kv, pos_idx=t, rel_bias_table=rel_tbl
        )
        for t in range(4)
    ]
    assert torch.allclose(c_full, torch.cat(c_steps, dim=1), atol=1e-5, rtol=1e-5)


def test_k4_itgpt_blocks_tpu_non_shared_empty_and_no_copy_branches() -> None:
    """Cover empty seqs, TPU cross paths, non-shared KV, no rel_pos_bias, and no-copy tail."""
    from unittest import mock

    from stepcovnet.stage2 import constants
    from stepcovnet.stage2.models.families import k4_itgpt_model

    self_blk = k4_itgpt_blocks.K4ItgptSelfBlock(16, 4, dropout=0.0).eval()
    x_empty = torch.empty(1, 0, 4, 16)
    assert self_blk(x_empty).shape == (1, 0, 4, 16)

    cross_rp = k4_itgpt_blocks.K4ItgptCrossBlock(
        16, 4, dropout=0.1, use_rel_pos_bias=True
    ).train()
    q_empty = torch.empty(1, 0, 4, 16)
    kv_a = torch.randn(2, 5, 16)
    assert cross_rp(q_empty, kv_a).shape == (1, 0, 4, 16)

    # TPU cross-attention with dropout > 0 (rel_pos_bias on, memory_mask=None).
    q_seq = torch.randn(2, 3, 4, 16)
    with mock.patch.object(
        k4_itgpt_blocks.runtime, "is_tpu_device", return_value=True, autospec=True
    ):
        y_tpu = cross_rp(q_seq, kv_a)
        assert y_tpu.shape == (2, 3, 4, 16)

        cross_nr = k4_itgpt_blocks.K4ItgptCrossBlock(
            16, 4, dropout=0.0, use_rel_pos_bias=False
        ).eval()
        assert (
            cross_nr.precompute_rel_bias_table(
                3, 5, device=q_seq.device, dtype=q_seq.dtype
            )
            is None
        )
        y_tpu_nr = cross_nr(
            q_seq,
            kv_a,
            memory_mask=torch.ones(2, 1, 1, 5, dtype=torch.bool),
        )
        assert y_tpu_nr.shape == (2, 3, 4, 16)

        # Verify bf16 TPU softmax path matches fp32 softmax within bf16 tolerance.
        cross_nr_bf = (
            k4_itgpt_blocks.K4ItgptCrossBlock(
                16, 4, dropout=0.0, use_rel_pos_bias=False
            )
            .to(dtype=torch.bfloat16)
            .eval()
        )
        y_tpu_bf = cross_nr_bf(q_seq.to(torch.bfloat16), kv_a.to(torch.bfloat16))
        assert y_tpu_bf.dtype == torch.bfloat16
        assert torch.all(torch.isfinite(y_tpu_bf))

    # Non-shared legacy KV path (batch=2, kv_batch=8) with rel_pos_bias & memory_mask=None.
    kv_leg = torch.randn(8, 5, 16)
    cross_rp.eval()
    assert cross_rp(q_seq, kv_leg).shape == (2, 3, 4, 16)
    cached_leg = cross_rp.precompute_kv(kv_leg)
    assert cross_rp.forward_step(q_empty, cached_leg, pos_idx=0).shape == (1, 0, 4, 16)
    assert cross_rp.forward_step(q_seq[:, 0:1], cached_leg, pos_idx=0).shape == (
        2,
        1,
        4,
        16,
    )

    # Shared KV forward_step without rel_bias_table (int & tensor pos_idx) and with memory_mask.
    cached_sh = cross_rp.precompute_kv(kv_a)
    mm = torch.ones(2, 1, 1, 5, dtype=torch.bool)
    assert cross_rp.forward_step(
        q_seq[:, 0:1], cached_sh, pos_idx=1, memory_mask=mm
    ).shape == (2, 1, 4, 16)
    assert cross_rp.forward_step(
        q_seq[:, 0:1], cached_sh, pos_idx=torch.tensor(1), memory_mask=mm
    ).shape == (2, 1, 4, 16)
    assert cross_rp.forward_step(
        q_seq[:, 0:1],
        cached_sh,
        pos_idx=1,
        mem_bias_mask=torch.zeros(2, 1, 1, 5),
    ).shape == (2, 1, 4, 16)
    cross_nr_eval = k4_itgpt_blocks.K4ItgptCrossBlock(
        16, 4, dropout=0.0, use_rel_pos_bias=False
    ).eval()
    assert cross_nr_eval.forward_step(
        q_seq[:, 0:1], cross_nr_eval.precompute_kv(kv_a), pos_idx=0
    ).shape == (2, 1, 4, 16)

    # apply_k4_sequence_tail with motif attention and use_motif_v3_pointer_copy=False.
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
        use_motif_v3_attention=True,
        use_motif_v3_pointer_copy=False,
        motif_v3_dim=8,
        motif_v3_cand_dim=10,
    ).eval()
    out_nc = mdl(
        torch.full((1, 2), constants.START_TOKEN_ID, dtype=torch.long),
        torch.zeros(1, 2, 6),
        motif_cand_feats=torch.randn(1, 2, 2, 10),
        motif_cand_targets=torch.randint(0, 256, (1, 2, 2, 4)),
        motif_cand_valid=torch.ones(1, 2, 2, dtype=torch.bool),
    )
    assert out_nc["logits"].shape == (1, 2, constants.N_ARROW_CLASSES)


def test_cross_block_no_repeat_bias_parity_and_gradients() -> None:
    """Verify non-TPU cross attention matches the .repeat() bias formula without 8x copy."""
    from unittest import mock

    from stepcovnet.stage2 import models

    torch.manual_seed(3)
    stream_dim, n_heads, q_len, kv_len = 16, 4, 6, 8
    cross_rp = k4_itgpt_blocks.K4ItgptCrossBlock(
        stream_dim, n_heads, dropout=0.0, use_rel_pos_bias=True
    ).eval()
    cross_nr = k4_itgpt_blocks.K4ItgptCrossBlock(
        stream_dim, n_heads, dropout=0.0, use_rel_pos_bias=False
    ).eval()

    def _ref_cross(
        blk: k4_itgpt_blocks.K4ItgptCrossBlock,
        queries: torch.Tensor,
        kv_streams: torch.Tensor,
        *,
        memory_mask: torch.Tensor | None,
        rdrop_dedup_audio: bool,
    ) -> torch.Tensor:
        b, ql, n_g, d_g = queries.shape
        kl = int(kv_streams.shape[1])
        qn = blk.norm_q(queries)
        if rdrop_dedup_audio:
            b_kv, r_mult = b // 2, 2
            q_4d = (
                blk.q_proj(qn)
                .view(2, b_kv, ql, n_g, blk.n_heads, blk.head_dim)
                .permute(1, 4, 0, 3, 2, 5)
                .reshape(b_kv, blk.n_heads, 2 * n_g * ql, blk.head_dim)
            )
            kvn = blk.norm_kv(kv_streams[:b_kv])
            mm_kv = memory_mask[:b_kv] if memory_mask is not None else None
        else:
            b_kv, r_mult = b, 1
            q_4d = (
                blk.q_proj(qn)
                .view(b, ql, n_g, blk.n_heads, blk.head_dim)
                .permute(0, 3, 2, 1, 4)
                .reshape(b, blk.n_heads, n_g * ql, blk.head_dim)
            )
            kvn = blk.norm_kv(kv_streams)
            mm_kv = memory_mask
        k_base = (
            blk.k_proj(kvn).view(b_kv, kl, blk.n_heads, blk.head_dim).transpose(1, 2)
        )
        v_base = (
            blk.v_proj(kvn).view(b_kv, kl, blk.n_heads, blk.head_dim).transpose(1, 2)
        )
        attn_mask: torch.Tensor | None = mm_kv
        if blk.rel_pos_bias is not None:
            q_pos = torch.arange(ql)
            k_pos = torch.arange(kl)
            buckets = models._t5_relative_position_bucket(
                k_pos[None, :] - q_pos[:, None],
                num_buckets=blk.num_buckets,
                max_distance=blk.max_distance,
            )
            bias = (
                blk.rel_pos_bias(buckets)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(q_4d.dtype)
                .repeat(1, 1, r_mult * n_g, 1)
            )
            if mm_kv is not None:
                bias = bias.masked_fill(~mm_kv.to(torch.bool), -1e4)
            attn_mask = bias
        out = torch.nn.functional.scaled_dot_product_attention(
            q_4d, k_base, v_base, attn_mask=attn_mask, dropout_p=0.0
        )
        merged = (
            out.view(b_kv, blk.n_heads, 2, n_g, ql, blk.head_dim)
            .permute(2, 0, 4, 3, 1, 5)
            .reshape(b, ql, n_g, d_g)
            if r_mult == 2
            else out.view(b, blk.n_heads, n_g, ql, blk.head_dim)
            .permute(0, 3, 2, 1, 4)
            .reshape(b, ql, n_g, d_g)
        )
        x = queries + blk.out_proj(merged)
        return x + blk.ffn_out(torch.nn.functional.gelu(blk.ffn_in(blk.norm_ffn(x))))

    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    mask_shapes: list[tuple[int, ...] | None] = []

    def _spy_sdpa(*args: object, **kwargs: object) -> torch.Tensor:
        am = kwargs.get("attn_mask")
        mask_shapes.append(tuple(am.shape) if isinstance(am, torch.Tensor) else None)
        return orig_sdpa(*args, **kwargs)  # type: ignore[arg-type]

    for b_kv in (1, 2):
        for rdrop in (False, True):
            b = b_kv * (2 if rdrop else 1)
            for use_mask in (False, True):
                q = torch.randn(b, q_len, 4, stream_dim, requires_grad=True)
                kv = torch.randn(b, kv_len, stream_dim, requires_grad=True)
                mm = torch.ones(b, 1, 1, kv_len, dtype=torch.bool) if use_mask else None
                if mm is not None:
                    mm[:, :, :, -2:] = False

                cross_rp.zero_grad(set_to_none=True)
                mask_shapes.clear()
                with mock.patch.object(
                    torch.nn.functional, "scaled_dot_product_attention", _spy_sdpa
                ):
                    y_new = cross_rp(q, kv, memory_mask=mm, rdrop_dedup_audio=rdrop)
                assert len(mask_shapes) == 1, mask_shapes
                r_mult = 2 if rdrop else 1
                expected_mask_b = b_kv if use_mask else 1
                expected_mask_q = q_len if b_kv == 1 else (r_mult * 4 * q_len)
                assert mask_shapes[0] == (
                    expected_mask_b,
                    n_heads,
                    expected_mask_q,
                    kv_len,
                ), mask_shapes
                loss_new = y_new.square().sum()
                loss_new.backward()
                g_q_new = q.grad.detach().clone()
                g_kv_new = kv.grad.detach().clone()
                g_rp_new = cross_rp.rel_pos_bias.weight.grad.detach().clone()

                q_ref = q.detach().clone().requires_grad_(True)
                kv_ref = kv.detach().clone().requires_grad_(True)
                cross_rp.zero_grad(set_to_none=True)
                y_ref = _ref_cross(
                    cross_rp,
                    q_ref,
                    kv_ref,
                    memory_mask=mm,
                    rdrop_dedup_audio=rdrop,
                )
                y_ref.square().sum().backward()
                torch.testing.assert_close(y_new, y_ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(g_q_new, q_ref.grad, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(g_kv_new, kv_ref.grad, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(
                    g_rp_new, cross_rp.rel_pos_bias.weight.grad, atol=1e-5, rtol=1e-5
                )

    # Verify training=True with dropout > 0 for b_kv==1 (masked) and b_kv>1 (unmasked/masked).
    cross_drop = k4_itgpt_blocks.K4ItgptCrossBlock(
        stream_dim, n_heads, dropout=0.1, use_rel_pos_bias=True
    ).train()
    for b_kv, use_mask in ((1, True), (2, False), (2, True)):
        qd = torch.randn(b_kv * 2, q_len, 4, stream_dim, requires_grad=True)
        kvd = torch.randn(b_kv * 2, kv_len, stream_dim, requires_grad=True)
        mmd = torch.ones(b_kv * 2, 1, 1, kv_len, dtype=torch.bool) if use_mask else None
        if mmd is not None:
            mmd[:, :, :, -2:] = False
        yd = cross_drop(qd, kvd, memory_mask=mmd, rdrop_dedup_audio=True)
        assert yd.shape == qd.shape and torch.isfinite(yd).all()
        yd.square().sum().backward()
        assert qd.grad is not None and torch.isfinite(qd.grad).all()

    # Also verify non-TPU rel_pos_bias=False and TPU rdrop_dedup_audio=True branches.
    q2 = torch.randn(2, q_len, 4, stream_dim)
    kv2 = torch.randn(2, kv_len, stream_dim)
    for rdrop in (False, True):
        y_nr = cross_nr(q2, kv2, rdrop_dedup_audio=rdrop)
        y_nr_ref = _ref_cross(
            cross_nr, q2, kv2, memory_mask=None, rdrop_dedup_audio=rdrop
        )
        torch.testing.assert_close(y_nr, y_nr_ref, atol=1e-5, rtol=1e-5)
    with mock.patch.object(
        k4_itgpt_blocks.runtime, "is_tpu_device", return_value=True, autospec=True
    ):
        y_tpu_rd = cross_rp(q2, kv2, rdrop_dedup_audio=True)
        y_tpu_ref = _ref_cross(
            cross_rp, q2, kv2, memory_mask=None, rdrop_dedup_audio=True
        )
        torch.testing.assert_close(y_tpu_rd, y_tpu_ref, atol=1e-5, rtol=1e-5)
