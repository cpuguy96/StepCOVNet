from __future__ import annotations

import torch

from stepcovnet.stage2.models.families import k4_ddcl_blocks


def test_public_all_exports_only() -> None:
    """``k4_ddcl_blocks.__all__`` exports strictly public symbols."""
    assert k4_ddcl_blocks.__all__
    assert all(not s.startswith("_") for s in k4_ddcl_blocks.__all__)
    for sym in k4_ddcl_blocks.__all__:
        assert hasattr(k4_ddcl_blocks, sym), sym


def test_causal_attn_block_static_kv_and_step_parity() -> None:
    """Verify ``K4DdclCausalAttnBlock`` static circular KV matches prefill + step."""
    torch.manual_seed(0)
    blk = k4_ddcl_blocks.K4DdclCausalAttnBlock(16, 4, dropout=0.0).eval()
    bsz, steps = 2, 4
    x = torch.randn(bsz * 4, steps, 16)
    full_out = blk(x, batch_size=bsz)

    kv_buf = blk.init_static_kv(bsz * 4, steps, device=x.device, dtype=x.dtype)
    step_ys = []
    for t in range(steps):
        y_t, kv_buf = blk.forward_step(
            x[:, t : t + 1], kv_buf, batch_size=bsz, pos_idx=t
        )
        step_ys.append(y_t)
    assert torch.allclose(full_out, torch.cat(step_ys, dim=1), atol=1e-5, rtol=1e-5)


def test_causal_attn_block_non_mult8_head_dim_parity() -> None:
    """Verify ``K4DdclCausalAttnBlock`` matches step decoding for head_dim % 8 != 0."""
    torch.manual_seed(1)
    blk = k4_ddcl_blocks.K4DdclCausalAttnBlock(20, 4, dropout=0.0).eval()
    bsz, steps = 2, 5
    x = torch.randn(bsz * 4, steps, 20)
    full_out = blk(x, batch_size=bsz)

    kv_buf: tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor] | None = None
    step_ys = []
    for t in range(steps):
        y_t, kv_buf = blk.forward_step(
            x[:, t : t + 1], kv_buf, batch_size=bsz, pos_idx=t
        )
        step_ys.append(y_t)
    assert torch.allclose(full_out, torch.cat(step_ys, dim=1), atol=1e-5, rtol=1e-5)


def test_k4_ddcl_blocks_edge_cases_cnn_and_motif_without_pointer() -> None:
    """Cover empty inv_freq, validation, zero seq_len, CNN inv feats, and no-copy motif."""
    import pytest

    from stepcovnet.stage2 import constants
    from stepcovnet.stage2.models.families import k4_ddcl_model

    x_small = torch.randn(1, 2, 1, 4)
    assert torch.equal(
        k4_ddcl_blocks.apply_rope_at_pos(x_small, torch.empty(0), 0), x_small
    )

    with pytest.raises(ValueError, match="divisible by n_heads"):
        k4_ddcl_blocks.K4DdclCausalAttnBlock(10, 4)

    blk_h1 = k4_ddcl_blocks.K4DdclCausalAttnBlock(4, 4, dropout=0.0).eval()
    assert blk_h1.inv_freq.numel() == 0
    x_empty = torch.empty(4, 0, 4)
    assert blk_h1(x_empty, batch_size=1).shape == (4, 0, 4)

    # Mel CNN audio branch: both raw & precomputed, k_tgt=1 & k_tgt=2, plus motif without copy.
    mdl_cnn = k4_ddcl_model.K4StreamDdclSelectionModel(
        aux_dim=6,
        audio_feature_type=constants.AUDIO_TYPE_MEL,
        audio_radius=3,
        use_cnn_audio=True,
        lstm_units=16,
        lstm_layers=1,
        lstm_dropout=0.0,
        fc_dims=(16, 16),
        fc_dropout=0.0,
        use_motif_v3_attention=True,
        use_motif_v3_pointer_copy=False,
        motif_v3_dim=8,
        motif_v3_cand_dim=10,
    ).eval()
    prev_t = torch.full((1, 3), constants.START_TOKEN_ID, dtype=torch.long)
    aux_t = torch.zeros(1, 3, 6)
    past_mel_1 = torch.randn(1, 7, 80, 3)
    out_raw_1 = mdl_cnn(
        prev_t,
        aux_t,
        past_audio=past_mel_1.unsqueeze(1),
        motif_cand_feats=torch.randn(1, 1, 2, 10),
        motif_cand_targets=torch.randint(0, 256, (1, 1, 2, 4)),
        motif_cand_valid=torch.ones(1, 1, 2, dtype=torch.bool),
    )
    assert out_raw_1["logits"].shape == (1, 256)

    past_mel_2 = torch.randn(1, 2, 2, 7, 80, 3)
    pre_cnn = mdl_cnn.precompute_freerun_audio_features(
        past_audio_seq=past_mel_2, chunk_size=1
    )
    out_pre_2 = mdl_cnn(
        prev_t,
        aux_t,
        precomputed_audio_feats=pre_cnn,
        target_steps=2,
    )
    assert out_pre_2["logits"].shape == (1, 2, 256)

    out_pre_1 = mdl_cnn(
        prev_t,
        aux_t,
        precomputed_audio_feats={"cnn_feat": pre_cnn["cnn_feat"][:, -1]},
        target_steps=1,
    )
    assert out_pre_1["logits"].shape == (1, 256)

    # BiAudio-only invariant features (past_branch=None, future_rhythm_branch=None).
    mdl_bi = k4_ddcl_model.K4StreamDdclSelectionModel(
        aux_dim=6,
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        lstm_units=16,
        lstm_layers=1,
        lstm_dropout=0.0,
        fc_dims=(16, 16),
        fc_dropout=0.0,
        use_biaudio_encoder=True,
        biaudio_layers=1,
    ).eval()
    assert mdl_bi(prev_t, aux_t)["logits"].shape == (1, 256)
