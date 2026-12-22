from __future__ import annotations

import types

import torch

from stepcovnet.stage1.models.families import aux_heads


def test_add_slot48_transient_logits_noop_when_none() -> None:
    dummy = types.SimpleNamespace(
        transient_stem=None,
        slot48_transient_head=None,
        slot48_tr_logit_scale=None,
    )
    logits = torch.randn(2, 4, 48)
    h_sub24 = torch.zeros(2, 4, 24, 8)
    beat_mask = torch.ones(2, 4, dtype=torch.bool)
    out = aux_heads.add_slot48_transient_logits(dummy, logits, h_sub24, None, beat_mask)
    assert torch.equal(out, logits)


def test_hold_event_temporal_conv_padding_invariance() -> None:
    """hold_event_temporal_conv=True must not leak padded-beat biases into real beats."""
    from stepcovnet.stage1.models import families as arch_families

    torch.manual_seed(0)
    model = arch_families.build_arch_model(
        arch_families.ARCH_CONFORMER,
        d_model=16,
        n_heads=2,
        n_layers=1,
        cnn_hidden=4,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        cond_dim=8,
        d_skip=8,
        feature_dim=16,
        hold_event_head=True,
        hold_event_temporal_conv=True,
        hold_active_head=True,
        use_audio_context=False,
    )
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    model.eval()

    audio = torch.randn(1, 16, 24, 16)
    in_short = {
        "audio": audio,
        "bpm": torch.tensor([[140.0]]),
        "difficulty": torch.tensor([[8.0]]),
        "beat_mask": torch.ones(1, 16, dtype=torch.bool),
    }
    bm_long = torch.zeros(1, 32, dtype=torch.bool)
    bm_long[:, :16] = True
    in_long = {
        "audio": torch.cat([audio, torch.randn(1, 16, 24, 16) * 50.0], dim=1),
        "bpm": torch.tensor([[140.0]]),
        "difficulty": torch.tensor([[8.0]]),
        "beat_mask": bm_long,
    }
    with torch.no_grad():
        logits_s, aux_s = model.forward_with_aux(in_short)
        logits_l, aux_l = model.forward_with_aux(in_long)
    assert aux_s is not None and aux_l is not None
    assert torch.allclose(logits_s, logits_l[:, :16], atol=1e-5)
    assert torch.allclose(
        aux_s["hold_start_logits"], aux_l["hold_start_logits"][:, :16], atol=1e-5
    )
    assert torch.allclose(
        aux_s["hold_end_logits"], aux_l["hold_end_logits"][:, :16], atol=1e-5
    )
    assert torch.allclose(
        aux_s["active_hold_logits"], aux_l["active_hold_logits"][:, :16], atol=1e-5
    )


def test_beat_transition_logits_masked_on_padded_beats() -> None:
    """beat_transition_logits must be zeroed on ~beat_mask even with non-zero padded audio."""
    from stepcovnet.stage1.models import families as arch_families

    torch.manual_seed(3)
    model = arch_families.build_arch_model(
        arch_families.ARCH_CONFORMER,
        d_model=16,
        n_heads=2,
        n_layers=1,
        cnn_hidden=4,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        cond_dim=8,
        d_skip=8,
        feature_dim=16,
        beat_transition_head=True,
        use_audio_context=False,
    )
    with torch.no_grad():
        assert model.trans_head is not None
        model.trans_head.weight.normal_(0.0, 0.5)
    model.eval()

    audio = torch.randn(1, 8, 24, 16)
    bm = torch.zeros(1, 8, dtype=torch.bool)
    bm[:, :4] = True
    with torch.no_grad():
        _, aux = model.forward_with_aux(
            {
                "audio": audio,
                "bpm": torch.tensor([[140.0]]),
                "difficulty": torch.tensor([[8.0]]),
                "beat_mask": bm,
            }
        )
    assert aux is not None
    assert float(aux["beat_transition_logits"][:, 4:].abs().max().item()) == 0.0


def test_aux_and_hold_heads_stay_fp32_under_autocast() -> None:
    """ItgptBeatAuxHead and ItgptHoldEventHead must return float32 under autocast."""
    from stepcovnet.stage1.models.baselines import encoders

    torch.manual_seed(5)
    h = torch.randn(2, 6, 32)
    beat_aux = encoders.ItgptBeatAuxHead(32, 48).eval()
    hold_head = encoders.ItgptHoldEventHead(
        32, 48, temporal_conv=True, active_hold_head=True, jump_head=True
    ).eval()
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        b_act, b_cnt, b_delta = beat_aux(h)
        hs, he, act, jmp, h_delta = hold_head.forward_all(h)
    for tensor in (b_act, b_cnt, b_delta, hs, he, act, jmp, h_delta):
        assert tensor is not None
        assert tensor.dtype == torch.float32


def test_apply_aux_heads_trans_single_beat_card_and_hold_dur() -> None:
    """Cover n_beats==1 transition, card_head, hold_dur_head, and audio fallback."""
    from stepcovnet.core import hold_duration

    dummy = types.SimpleNamespace(
        beat_aux=None,
        hold_event=None,
        vocab_head=None,
        card_head=torch.nn.Linear(8, 6),
        trans_head=torch.nn.Linear(24, 1),
        global_style_refiner=None,
        offset_head=None,
        hold_dur_head=torch.nn.Linear(8, 48 * hold_duration.HOLD_DUR_NUM_BUCKETS),
    )
    logits = torch.zeros(1, 1, 48)
    h = torch.randn(1, 1, 8)
    audio = torch.ones(1, 1, 4, 4)
    _, aux = aux_heads.apply_aux_heads(
        dummy, logits, h, audio=audio, beat_mask=torch.ones(1, 1, dtype=torch.bool)
    )
    assert aux is not None
    assert aux["beat_transition_logits"].shape == (1, 1)
    assert aux["beat_card_logits"].shape == (1, 1, 6)
    assert aux["hold_dur_logits"].shape == (
        1,
        1,
        48,
        hold_duration.HOLD_DUR_NUM_BUCKETS,
    )

    # Also cover beat_mask=None and audio=None branches
    dummy_no_card = types.SimpleNamespace(
        beat_aux=None,
        hold_event=None,
        vocab_head=None,
        card_head=None,
        trans_head=torch.nn.Linear(24, 1),
        global_style_refiner=None,
        offset_head=None,
        hold_dur_head=None,
    )
    _, aux2 = aux_heads.apply_aux_heads(dummy_no_card, logits, h)
    assert aux2 is not None and "beat_transition_logits" in aux2

    # Cover hold_dur_head with aux=None initially
    dummy_hd = types.SimpleNamespace(
        beat_aux=None,
        hold_event=None,
        vocab_head=None,
        card_head=None,
        trans_head=None,
        global_style_refiner=None,
        offset_head=None,
        hold_dur_head=torch.nn.Linear(8, 48 * hold_duration.HOLD_DUR_NUM_BUCKETS),
    )
    _, aux_hd = aux_heads.apply_aux_heads(dummy_hd, logits, h)
    assert aux_hd is not None and "hold_dur_logits" in aux_hd

    # Cover _compiled_extract_acoustic_novelty branch in add_beat_audio_context
    dummy_ctx = types.SimpleNamespace(
        use_audio_context=False,
        sub_ctx_proj=None,
        beat_ctx_proj=None,
        use_acoustic_novelty=True,
        novelty_proj=torch.nn.Linear(25, 8),
        _compiled_extract_acoustic_novelty=lambda a, bm: torch.zeros(
            a.shape[0], a.shape[1], 25
        ),
    )
    out_ctx = aux_heads.add_beat_audio_context(
        dummy_ctx,
        torch.zeros(1, 2, 8),
        {"audio": torch.ones(1, 2, 4, 4)},
        None,
        torch.ones(1, 2, dtype=torch.bool),
    )
    assert out_ctx.shape == (1, 2, 8)
