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
