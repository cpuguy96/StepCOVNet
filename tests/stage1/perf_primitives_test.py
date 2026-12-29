from __future__ import annotations

from unittest import mock

import pytest
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.nn import deltanet, norms
from stepcovnet.stage1 import global_style
from stepcovnet.stage1.models.baselines import encoders
from stepcovnet.stage1.models.families import cascade_head, common
from stepcovnet.stage1.trainers import intro_aug, tempo_octave_aug


def test_any_nonzero_matches_abs_amax_and_propagates_nan() -> None:
    """Zero-alloc ``any_nonzero`` matches finite ``abs().amax() > 0`` and preserves NaN."""
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.zeros((2, 4, 3, 5), dtype=dt)
        x[0, 1, 2, 4] = 1e-2
        x[1, 3, 0, 1] = -1e-2
        x[0, 2, 1, 0] = -0.0
        assert torch.equal(
            common.any_nonzero(x, start_dim=2),
            x.abs().amax(dim=(2, 3)) > 0,
        )
        x_nan = torch.zeros((1, 2, 2, 2), dtype=dt)
        x_nan[0, 1, 0, 1] = float("nan")
        assert common.any_nonzero(x_nan, start_dim=2).tolist() == [[False, True]]

    assert common.any_nonzero(torch.tensor([0.0, 1.0]), start_dim=2).tolist() == [
        False,
        True,
    ]
    assert common.any_nonzero(torch.tensor([False, True]), start_dim=2).tolist() == [
        False,
        True,
    ]


@pytest.mark.parametrize(
    ("kernel_size", "dilation", "with_bias", "with_pad"),
    [(3, 1, True, True), (3, 2, False, True), (3, 4, True, True), (1, 1, True, False)],
)
def test_dilated_conv1d_last_channel_forward_and_backward_parity(
    kernel_size: int, dilation: int, with_bias: bool, with_pad: bool
) -> None:
    """Channel-last dilated Conv1d matches ``conv(x.T).T`` in forward and backward."""
    torch.manual_seed(7)
    pad = ((kernel_size - 1) * dilation // 2) if with_pad else 0
    conv = nn.Conv1d(
        12, 16, kernel_size=kernel_size, padding=pad, dilation=dilation, bias=with_bias
    )
    x_got = torch.randn(2, 17, 12, requires_grad=True)
    x_ref = x_got.detach().clone().requires_grad_(True)
    y_ref = conv(x_ref.transpose(1, 2)).transpose(1, 2)
    y_got = common.dilated_conv1d_last_channel(conv, x_got)
    assert torch.allclose(y_ref, y_got, atol=1e-5, rtol=1e-5)
    y_ref.sum().backward()
    y_got.sum().backward()
    assert x_ref.grad is not None and x_got.grad is not None
    assert torch.allclose(x_ref.grad, x_got.grad, atol=1e-5, rtol=1e-5)


def test_rmsnorm_exact_zero_and_nan_propagation() -> None:
    """``ItgptRmsNorm`` keeps exact-zero/-0.0 rows zero and propagates NaN."""
    rm = norms.ItgptRmsNorm(16)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(2, 3, 16, dtype=dt)
        x[0, 1] = 0.0
        x[1, 0] = -0.0
        y = rm(x)
        assert y.dtype == dt
        assert (y[0, 1] == 0).all() and (y[1, 0] == 0).all()
        x_nan = torch.zeros(1, 2, 16, dtype=dt)
        x_nan[0, 1, 3] = float("nan")
        y_nan = rm(x_nan)
        assert (y_nan[0, 0] == 0).all() and torch.isnan(y_nan[0, 1]).any()


def test_cascade_and_global_style_subdiv_gemm_and_compiled_hook() -> None:
    """Subdivision GEMM matches index_select means and compiled hooks dispatch cleanly."""
    torch.manual_seed(11)
    p = torch.rand(2, 8, 48)
    groups = global_style.build_subdivision_index_groups(48)
    ref = torch.stack([p[..., list(g)].mean(dim=-1) for g in groups], dim=-1)

    ch = cascade_head.HierarchicalSubsetCascadeHead(32)
    assert torch.allclose(
        cascade_head._compute_subdivision_probs(p, ch._subdiv_weights_buf()),
        ref,
        atol=1e-6,
        rtol=1e-6,
    )
    gs = global_style.GlobalSongStyleRefiner(32)
    assert torch.allclose(gs._compute_subdivision_probs(p), ref, atol=1e-6, rtol=1e-6)

    # Cached musical noise mask returns same tensor object on repeated lookups,
    # and compiling mode skips inserting into the cache.
    dev = torch.device("cpu")
    prev_mask = cascade_head._MUSICAL_MASK_CACHE.pop(dev, None)
    try:
        with mock.patch.object(
            torch.compiler, "is_compiling", return_value=True, autospec=True
        ):
            m_compiling = cascade_head._get_musical_noise_mask(dev)
        assert dev not in cascade_head._MUSICAL_MASK_CACHE
        assert m_compiling.shape == (1, 1, 48) and m_compiling.dtype == torch.bool
        m1 = cascade_head._get_musical_noise_mask(dev)
        m2 = cascade_head._get_musical_noise_mask(dev)
        assert m1 is m2 and m1.shape == (1, 1, 48) and m1.dtype == torch.bool
    finally:
        if prev_mask is not None:
            cascade_head._MUSICAL_MASK_CACHE[dev] = prev_mask

    # Empty subdivision group leaves its weight column zeroed.
    sw_empty = cascade_head._build_subdivision_weight_matrix(((0, 2), ()), 4)
    assert sw_empty[:, 1].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert sw_empty[:, 0].tolist() == [0.5, 0.0, 0.5, 0.0]

    # Exercise compiled-hook dispatch path without invoking Inductor on CPU.
    h = torch.randn(2, 8, 32)
    base_l = torch.randn(2, 8, 48)
    bm = torch.ones(2, 8, dtype=torch.bool)
    ch._compiled_forward = ch._forward_impl
    out_c, kd, ad = ch(
        base_l,
        h,
        parent_probs=p,
        child_density=torch.full((2, 1), 2.0),
        parent_density=torch.full((2, 1), 3.0),
        bpm=torch.full((2, 1), 140.0),
        beat_mask=bm,
        audio_nonzero=bm,
        has_parent=torch.ones(2, 1),
    )
    assert out_c.shape == (2, 8, 48) and kd is not None and ad is not None

    gs._compiled_forward = gs._forward_impl
    out_g, draft_g = gs(h, base_l, bm, bm)
    assert out_g.shape == (2, 8, 48) and draft_g.shape == (2, 8, 48)


def test_deltanet_fused_ab_proj_matches_unfused_and_bidirectional_runs() -> None:
    """Fused ``a_proj``/``b_proj`` GEMM matches separate projections bit-closely."""
    torch.manual_seed(3)
    dn_fwd = deltanet.ChunkedGatedDeltaNet(d_model=32, n_heads=4, chunk_size=8)
    dn_bwd = deltanet.ChunkedGatedDeltaNet(d_model=32, n_heads=4, chunk_size=8)
    x = torch.randn(2, 16, 32)
    bm = torch.ones(2, 16, dtype=torch.bool)

    q, k, v, log_a, beta = dn_fwd._prep(x, valid_mask=bm)
    ref_la = nn_func.logsigmoid(dn_fwd.a_proj(x).float()).transpose(1, 2)
    ref_beta = torch.sigmoid(dn_fwd.b_proj(x).float()).transpose(1, 2)
    assert torch.allclose(log_a, ref_la, atol=1e-6, rtol=1e-6)
    assert torch.allclose(beta, ref_beta, atol=1e-6, rtol=1e-6)
    assert q.shape == (2, 4, 16, 8) and k.shape == q.shape and v.shape == q.shape

    y_f, y_b = deltanet.bidirectional_gated_deltanet_forward(
        dn_fwd, dn_bwd, x, valid_mask=bm
    )
    assert y_f.shape == x.shape and y_b.shape == x.shape
    assert torch.isfinite(y_f).all() and torch.isfinite(y_b).all()

    # Non-Linear a_proj/b_proj falls back to separate projections with parity.
    orig_a = dn_fwd.a_proj
    dn_fwd.a_proj = nn.Sequential(orig_a)
    try:
        _, _, _, log_a_fb, beta_fb = dn_fwd._prep(x, valid_mask=bm)
    finally:
        dn_fwd.a_proj = orig_a
    assert torch.allclose(log_a_fb, ref_la, atol=1e-6, rtol=1e-6)
    assert torch.allclose(beta_fb, ref_beta, atol=1e-6, rtol=1e-6)


def test_hold_event_temporal_conv_last_channel_matches_conv1d() -> None:
    """Channel-last depthwise temporal conv in ``ItgptHoldEventHead`` matches Conv1d."""
    torch.manual_seed(19)
    head = encoders.ItgptHoldEventHead(32, temporal_conv=True)
    h = torch.randn(2, 12, 32)
    bm = torch.ones(2, 12, dtype=torch.bool)
    bm[1, 9:] = False
    hs, he, _, _, delta = head.forward_all(h, beat_mask=bm)
    assert hs.shape == (2, 12, 48) and he.shape == (2, 12, 48)
    assert (delta[1, 9:] == 0.0).all()

    feat = nn_func.gelu(head.proj(head.norm(h))) * bm.unsqueeze(-1).float()
    assert head.temporal_conv is not None
    ref_conv = head.temporal_conv(feat.transpose(1, 2)).transpose(1, 2)
    got_conv = common.depthwise_conv_last_channel(head.temporal_conv, feat)
    assert torch.allclose(ref_conv, got_conv, atol=1e-5, rtol=1e-5)

    # Bias-free temporal_conv also executes cleanly and preserves mask invariance.
    head.temporal_conv.bias = None
    hs_nb, he_nb, _, _, delta_nb = head.forward_all(h, beat_mask=bm)
    assert hs_nb.shape == (2, 12, 48) and he_nb.shape == (2, 12, 48)
    assert (delta_nb[1, 9:] == 0.0).all()


def test_tempo_octave_chunked_double_and_edge_rows() -> None:
    """Chunked ``_double_beat_frames`` matches unchunked interpolate and handles edges."""
    torch.manual_seed(5)
    for n_src in (1, 64, 65, 130):
        row = torch.randn(2 * n_src + 2, 6, 8)
        src_flat = row[:n_src].reshape(n_src * 6, 8)
        ref_up = (
            nn_func.interpolate(
                src_flat.transpose(0, 1).unsqueeze(0),
                size=2 * n_src * 6,
                mode="linear",
                align_corners=False,
            )
            .squeeze(0)
            .transpose(0, 1)
            .reshape(2 * n_src, 6, 8)
        )
        ref = torch.zeros_like(row)
        ref[: 2 * n_src] = ref_up
        out_buf = torch.empty_like(row)
        got = tempo_octave_aug._double_beat_frames(row, n_src, out=out_buf)
        assert got is out_buf
        assert torch.allclose(ref, got, atol=1e-6, rtol=1e-6)

    # Impulse indices across chunk boundary stay crisp on even frames.
    row_imp = torch.randn(140, 4, 5)
    got_imp = tempo_octave_aug._double_beat_frames(row_imp, 68, impulse_indices=(1, 4))
    flat_imp = got_imp[:136].reshape(136 * 4, 5)
    src_imp = row_imp[:68].reshape(68 * 4, 5)
    assert torch.equal(flat_imp[0::2, [1, 4]], src_imp[:, [1, 4]])
    assert (flat_imp[1::2, [1, 4]] == 0).all()

    # _halve_beat_frames with caller-provided out buffer reuses it cleanly.
    row_h = torch.randn(10, 4, 5)
    out_h = torch.full_like(row_h, 99.0)
    got_h = tempo_octave_aug._halve_beat_frames(row_h, 4, out=out_h)
    ref_h = tempo_octave_aug._halve_beat_frames(row_h, 4)
    assert got_h is out_h
    assert torch.equal(got_h, ref_h)

    # apply_tempo_octave_aug with precomputed counts, identity row, and edge n_val<=1 / n_src=0
    audio = torch.randn(3, 8, 4, 6)
    slots = torch.zeros(3, 8, 48)
    mask = torch.tensor(
        [
            [1, 0, 0, 0, 0, 0, 0, 0],  # n_val=1, HALF -> n_new=0 edge copy
            [0, 0, 0, 0, 0, 0, 0, 0],  # n_val=0, DOUBLE -> n_src=0 edge copy
            [1, 1, 1, 1, 0, 0, 0, 0],  # IDENTITY copy
        ],
        dtype=torch.float32,
    )
    out_inp, *_ = tempo_octave_aug.apply_tempo_octave_aug(
        {"audio": audio, "bpm": torch.full((3, 1), 150.0)},
        slots,
        mask,
        modes=[
            tempo_octave_aug.OCTAVE_MODE_HALF,
            tempo_octave_aug.OCTAVE_MODE_DOUBLE,
            tempo_octave_aug.OCTAVE_MODE_IDENTITY,
        ],
        training=True,
        valid_beat_counts=[1, 0, 4],
    )
    assert torch.equal(out_inp["audio"], audio)


def test_intro_aug_valid_counts_and_audio_nonzero_fallback() -> None:
    """``intro_aug`` honors ``valid_beat_counts`` and uses zero-alloc audio fallback."""
    audio = torch.zeros(1, 12, 4, 6)
    audio[0, 0, 0, 0] = 1.0  # audible intro beat 0
    slots = torch.zeros(1, 12, 48)
    slots[0, 4, 0] = 1.0
    mask = torch.ones(1, 12)
    weights = intro_aug.compute_audible_intro_beat_weights(
        {"audio": audio}, slots, mask, neg_weight=0.35, max_beats=8
    )
    assert weights is not None
    assert float(weights[0, 0]) == pytest.approx(0.35)
    assert float(weights[0, 1]) == pytest.approx(1.0)
    assert float(weights[0, 4]) == pytest.approx(1.0)

    out_inp, _, out_mask, *_ = intro_aug.apply_intro_crop_aug(
        {"audio": audio},
        slots,
        mask,
        prob=1.0,
        max_beats=8,
        crop_shifts=[4],
        min_remaining_beats=4,
        training=True,
        valid_beat_counts=[12],
    )
    assert int(out_mask[0].sum().item()) == 8
    assert torch.equal(out_inp["audio"][0, :8], audio[0, 4:])
