"""Tests for Moonshot #10 Stage-1 families: Stage1Axial2DNet & Stage1SelectiveSSM."""

from __future__ import annotations

import json
import time

import pytest
import torch

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.itgpt import (
    arch_families,
    config,
    constants,
    losses,
    trainers,
)


def _small_kwargs(arch: str, **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 3,
        "cnn_hidden": 4,
        "dropout_rate": 0.0,
        "drop_path_rate": 0.0,
        "cond_dim": 8,
        "d_skip": 8,
        "feature_dim": 16,
    }
    if arch == arch_families.ARCH_STAGE1_AXIAL_2D:
        base["conformer_interval"] = 3
        base["gla_chunk_size"] = 8
    elif arch == arch_families.ARCH_STAGE1_SELECTIVE_SSM:
        base["ssm_d_state"] = 8
        base["ssm_expand"] = 2
        base["ssm_chunk_size"] = 8
    base.update(overrides)
    return base


def _make_inputs(
    batch_size: int = 2,
    n_beats: int = 32,
    feature_dim: int = 16,
    *,
    seed: int = 0,
    audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
    include_transient: bool = True,
    beat_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    if audio_feature_type == ddcl_constants.AUDIO_FEATURE_LOGMEL:
        audio = torch.randn(
            batch_size,
            n_beats,
            constants.N_FRAMES_PER_BEAT,
            constants.N_MELS,
            constants.N_CHANNELS,
            generator=gen,
        )
    else:
        audio = torch.randn(
            batch_size,
            n_beats,
            constants.CNN_FRAMES_OUT,
            feature_dim,
            generator=gen,
        )
    out: dict[str, torch.Tensor] = {
        "audio": audio,
        "bpm": torch.full((batch_size, 1), 140.0, dtype=torch.float32),
        "difficulty": torch.full((batch_size, 1), 8.5, dtype=torch.float32),
    }
    if include_transient:
        out["transient"] = torch.randn(
            batch_size,
            n_beats,
            constants.CNN_FRAMES_OUT,
            ddcl_constants.TRANSIENT_FEATURE_DIM,
            generator=gen,
        )
    if beat_mask is not None:
        out["beat_mask"] = beat_mask
    return out


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_STAGE1_AXIAL_2D,
        arch_families.ARCH_STAGE1_SELECTIVE_SSM,
    ],
)
def test_registry_shape_bt_head_and_config_roundtrip(arch: str) -> None:
    """Verify STAGE1_ARCH_FAMILIES registration, (B,T,48)/(B,T) shapes, and config roundtrip."""
    assert arch in constants.MODEL_ARCHES
    assert arch in arch_families.SUPPORTED_ARCHES
    assert arch in arch_families.ARCH_REGISTRY
    assert arch in arch_families.STAGE1_ARCH_FAMILIES

    model = arch_families.build_arch_model(
        arch,
        **_small_kwargs(
            arch,
            use_audio_context=True,
            use_transient_stream=True,
            use_acoustic_novelty=True,
            use_subbeat_skip=True,
            subbeat_skip_multiscale=True,
            subbeat_skip_film=True,
            beat_aux_head=True,
            hold_event_head=True,
            beat_vocab_size=30,
            beat_cardinality_head=True,
            beat_transition_head=True,
            self_cond_prob=0.5,
            self_cond_dropout=0.25,
            self_cond_mask_top_ratio=0.35,
            use_song_progress=True,
        ),
    )
    cfg = model.model_config()
    assert cfg["arch"] == arch
    assert cfg["use_transient_stream"] is True
    assert cfg["use_acoustic_novelty"] is True
    assert cfg["beat_transition_head"] is True
    assert cfg["subbeat_skip_multiscale"] is True
    assert cfg["subbeat_skip_film"] is True

    raw_json = json.loads(json.dumps(cfg))
    cfg_arch = str(raw_json.pop("arch"))
    rebuilt = arch_families.build_arch_model(cfg_arch, **raw_json)
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    rebuilt.eval()

    inputs = _make_inputs(batch_size=2, n_beats=24, feature_dim=16)
    with torch.no_grad():
        logits, aux = rebuilt.forward_with_aux(inputs)
        probs = rebuilt(inputs)
        p_any, p_hs, p_he = rebuilt.forward_with_hold_probs(inputs)
    assert logits.shape == (2, 24, constants.N_SLOTS)
    assert probs.shape == (2, 24, constants.N_SLOTS)
    assert logits.dtype == torch.float32
    assert p_hs is not None and p_hs.shape == (2, 24, constants.N_SLOTS)
    assert p_he is not None and p_he.shape == (2, 24, constants.N_SLOTS)
    assert torch.allclose(probs, p_any, atol=1e-5)

    assert aux is not None
    assert aux["beat_transition_logits"].shape == (2, 24)
    assert aux["beat_active_logit"].shape == (2, 24)
    assert aux["beat_count_pred"].shape == (2, 24)
    assert aux["beat_vocab_logits"].shape == (2, 24, 32)
    assert aux["beat_card_logits"].shape == (2, 24, 6)


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_STAGE1_AXIAL_2D,
        arch_families.ARCH_STAGE1_SELECTIVE_SSM,
    ],
)
@pytest.mark.parametrize(
    ("use_transient", "use_novelty"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_strict_zeros_invariance_and_silence_grounding(
    arch: str,
    use_transient: bool,
    use_novelty: bool,
) -> None:
    """Verify exact 0.0 drift on silence across transient/novelty flags and bt_head == 0."""
    torch.manual_seed(11)
    base = arch_families.build_arch_model(
        arch,
        **_small_kwargs(
            arch,
            use_transient_stream=False,
            use_acoustic_novelty=False,
            subbeat_skip_multiscale=True,
            subbeat_skip_film=True,
            beat_transition_head=True,
            beat_vocab_size=16,
            self_cond_prob=1.0,
            self_cond_dropout=0.0,
        ),
    )
    enh = arch_families.build_arch_model(
        arch,
        **_small_kwargs(
            arch,
            use_transient_stream=use_transient,
            use_acoustic_novelty=use_novelty,
            subbeat_skip_multiscale=True,
            subbeat_skip_film=True,
            beat_transition_head=True,
            beat_vocab_size=16,
            self_cond_prob=1.0,
            self_cond_dropout=0.0,
        ),
    )
    enh.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        for name, param in enh.named_parameters():
            if any(tag in name for tag in ("transient_", "novelty_proj")):
                param.uniform_(-0.3, 0.3)

    base.eval()
    enh.eval()

    bsz, t_real, t_pad = 2, 14, 24
    mask = torch.cat(
        [torch.ones(bsz, t_real), torch.zeros(bsz, t_pad - t_real)],
        dim=1,
    )
    zeros_in = {
        "audio": torch.zeros(bsz, t_pad, constants.CNN_FRAMES_OUT, 16),
        "transient": torch.zeros(
            bsz, t_pad, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
        ),
        "bpm": torch.full((bsz, 1), 138.0),
        "difficulty": torch.full((bsz, 1), 9.0),
        "beat_mask": mask,
    }
    with torch.no_grad():
        base_logits, _ = base.forward_with_aux(zeros_in)
        enh_logits, enh_aux = enh.forward_with_aux(zeros_in)
    assert float((enh_logits - base_logits).abs().max().item()) == 0.0
    assert float((torch.sigmoid(enh_logits) > 0.5).sum().item()) == 0.0
    assert enh_aux is not None
    assert float(enh_aux["beat_transition_logits"].abs().max().item()) == 0.0

    patterns = torch.zeros((17, constants.N_SLOTS))
    patterns[1, 0] = 1.0
    blended = losses.apply_beat_vocab_decode_blend(
        enh_logits,
        enh_aux["beat_vocab_logits"],
        patterns,
        zeros_in["audio"],
        blend_weight=0.5,
        vocab_temp=0.75,
    )
    torch.testing.assert_close(blended, enh_logits, atol=1e-6, rtol=1e-6)


def test_core_mixers_strict_zero_to_zero_and_ssm_scan_parity() -> None:
    """Verify LocalGridWindowAttention & SelectiveSSM map 0 -> 0 and match ref recurrence."""
    torch.manual_seed(7)
    # 1. LocalGridWindowAttention: exact 0.0 on zero input even with trained pos_emb.
    win_attn = arch_families._LocalGridWindowAttention(32, 4, 0.0).eval()
    mask_win = torch.ones((4, 1, 24, 72), dtype=torch.bool)
    z_q = torch.zeros(4, 24, 32)
    z_kv = torch.zeros(4, 72, 32)
    with torch.no_grad():
        assert float(win_attn(z_q, z_kv, attn_mask=mask_win).abs().max().item()) == 0.0

    # 2. SelectiveSSM & _chunked_diagonal_ssm_scan exact equivalence to recurrent_ref.
    for seq_len in (1, 13, 37):
        u = torch.randn(2, seq_len, 24)
        delta = torch.nn.functional.softplus(torch.randn(2, seq_len, 24))
        a_log = torch.randn(24, 8)
        b_in = torch.randn(2, seq_len, 8)
        c_out = torch.randn(2, seq_len, 8)
        d_skip = torch.randn(24)
        vm = torch.ones(2, seq_len, dtype=torch.bool)
        if seq_len > 5:
            vm[0, -3:] = False
            vm[1, -5:] = False
        y_ref = arch_families.selective_ssm_recurrent_ref(
            u, delta, a_log, b_in, c_out, d_skip, valid_mask=vm
        )
        y_scan = arch_families._chunked_diagonal_ssm_scan(
            u, delta, a_log, b_in, c_out, d_skip, chunk_size=8, valid_mask=vm
        )
        torch.testing.assert_close(y_scan, y_ref, atol=1e-5, rtol=1e-5)

    # 3. _SelectiveSSM module parity (chunked vs recurrent) + exact 0 -> 0 invariance.
    ssm = arch_families._SelectiveSSM(32, d_state=8, expand=2, chunk_size=8).eval()
    x = torch.randn(2, 21, 32)
    vm21 = torch.ones(2, 21, dtype=torch.bool)
    vm21[0, 15:] = False
    with torch.no_grad():
        y_fast = ssm(x, valid_mask=vm21, recurrent=False)
        y_rec = ssm(x, valid_mask=vm21, recurrent=True)
        torch.testing.assert_close(y_fast, y_rec, atol=1e-5, rtol=1e-5)
        y_zero = ssm(torch.zeros_like(x), valid_mask=vm21, recurrent=False)
        assert float(y_zero.abs().max().item()) == 0.0


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_STAGE1_AXIAL_2D,
        arch_families.ARCH_STAGE1_SELECTIVE_SSM,
    ],
)
def test_tail_padding_invariance_gradients_bf16_and_fullgraph_compile(
    arch: str,
) -> None:
    """Verify tail-padding invariance, finite grads on all params, bf16, and fullgraph compile."""
    torch.manual_seed(23)
    model = arch_families.build_arch_model(
        arch,
        **_small_kwargs(
            arch,
            d_model=16,
            n_heads=2,
            n_layers=2,
            **(
                {"conformer_interval": 2, "gla_chunk_size": 4}
                if arch == arch_families.ARCH_STAGE1_AXIAL_2D
                else {"ssm_d_state": 4, "ssm_chunk_size": 4}
            ),
            use_audio_context=True,
            use_transient_stream=True,
            use_acoustic_novelty=True,
            subbeat_skip_multiscale=True,
            subbeat_skip_film=True,
            beat_aux_head=True,
            hold_event_head=True,
            beat_vocab_size=16,
            beat_cardinality_head=True,
            beat_transition_head=True,
            self_cond_prob=0.5,
            self_cond_mask_top_ratio=0.3,
        ),
    )

    # Tail-padding invariance with noisy garbage in padded beats.
    model.eval()
    t_real = 20
    real_audio = torch.randn(1, t_real, constants.CNN_FRAMES_OUT, 16)
    real_tr = torch.randn(
        1, t_real, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
    )
    m32 = torch.zeros(1, 32, dtype=torch.bool)
    m32[:, :t_real] = True
    m64 = torch.zeros(1, 64, dtype=torch.bool)
    m64[:, :t_real] = True
    inp32 = {
        "audio": torch.cat(
            [real_audio, torch.randn(1, 12, constants.CNN_FRAMES_OUT, 16) * 20.0],
            dim=1,
        ),
        "transient": torch.cat(
            [
                real_tr,
                torch.randn(
                    1,
                    12,
                    constants.CNN_FRAMES_OUT,
                    ddcl_constants.TRANSIENT_FEATURE_DIM,
                )
                * 20.0,
            ],
            dim=1,
        ),
        "bpm": torch.tensor([[145.0]]),
        "difficulty": torch.tensor([[8.0]]),
        "beat_mask": m32,
    }
    inp64 = {
        "audio": torch.cat(
            [real_audio, torch.randn(1, 44, constants.CNN_FRAMES_OUT, 16) * 35.0],
            dim=1,
        ),
        "transient": torch.cat(
            [
                real_tr,
                torch.randn(
                    1,
                    44,
                    constants.CNN_FRAMES_OUT,
                    ddcl_constants.TRANSIENT_FEATURE_DIM,
                )
                * 35.0,
            ],
            dim=1,
        ),
        "bpm": torch.tensor([[145.0]]),
        "difficulty": torch.tensor([[8.0]]),
        "beat_mask": m64,
    }
    with torch.no_grad():
        l32, a32 = model.forward_with_aux(inp32)
        l64, a64 = model.forward_with_aux(inp64)
    assert float((l32[:, :t_real] - l64[:, :t_real]).abs().max().item()) <= 5e-5
    assert a32 is not None and a64 is not None
    assert (
        float(
            (
                a32["beat_transition_logits"][:, :t_real]
                - a64["beat_transition_logits"][:, :t_real]
            )
            .abs()
            .max()
            .item()
        )
        <= 5e-5
    )

    # Train gradient flow across all parameters (including Pass-2 draft_proj).
    model.train()
    inp_tr = _make_inputs(batch_size=2, n_beats=24, feature_dim=16)
    logits_p1, _ = model.forward_with_aux(inp_tr)
    draft, _ = model.build_self_cond_draft_probs(
        logits_p1, inp_tr, dropout_p=0.1, mask_top_ratio=0.3
    )
    logits_p2, aux_p2 = model.forward_with_aux(inp_tr, draft_probs=draft)
    assert aux_p2 is not None
    loss = (
        logits_p2.square().mean()
        + aux_p2["beat_active_logit"].square().mean()
        + aux_p2["beat_count_pred"].square().mean()
        + aux_p2["hold_start_logits"].square().mean()
        + aux_p2["hold_end_logits"].square().mean()
        + aux_p2["beat_vocab_logits"].square().mean()
        + aux_p2["beat_card_logits"].square().mean()
        + aux_p2["beat_transition_logits"].square().mean()
    )
    model.zero_grad(set_to_none=True)
    loss.backward()
    missing_grads = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is None
    ]
    assert missing_grads == []
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )

    # bf16 autocast stability + fullgraph torch.compile eval and train.
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        bf16_logits, _ = model.forward_with_aux(inp_tr)
        bf16_loss = bf16_logits.square().mean()
    assert torch.isfinite(bf16_loss)
    bf16_loss.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )

    inp_comp = _make_inputs(batch_size=1, n_beats=8, feature_dim=16)
    try:
        model.eval()
        compiled_eval = torch.compile(
            model.forward_with_aux, backend="eager", fullgraph=True
        )
        with torch.no_grad():
            eager_out, _ = model.forward_with_aux(inp_comp)
            comp_out, _ = compiled_eval(inp_comp)
        torch.testing.assert_close(comp_out, eager_out, atol=1e-5, rtol=1e-5)

        model.train()
        compiled_train = torch.compile(
            model.forward_with_aux, backend="eager", fullgraph=True
        )
        tr_out, _ = compiled_train(inp_comp)
        model.zero_grad(set_to_none=True)
        tr_out.square().mean().backward()
        assert all(
            torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_STAGE1_AXIAL_2D,
        arch_families.ARCH_STAGE1_SELECTIVE_SSM,
    ],
)
def test_trainer_config_builder_and_logmel_compatibility(arch: str) -> None:
    """Verify ItgptExperimentConfig -> trainers.build_model and logmel input support."""
    exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            transient_cache_suffix=ddcl_constants.TRANSIENT_CACHE_SUFFIX,
        ),
        model=config.ItgptModelConfig(
            model_arch=arch,
            d_model=32,
            n_heads=4,
            n_enc_layers=2,
            cnn_hidden=4,
            dropout_rate=0.0,
            use_audio_context=True,
            use_transient_stream=True,
            use_acoustic_novelty=True,
            subbeat_skip_multiscale=True,
            subbeat_skip_film=True,
            beat_transition_head=True,
            self_cond_prob=0.5,
        ),
    )
    if arch == arch_families.ARCH_STAGE1_AXIAL_2D:
        loaded_m = config.ItgptModelConfig.from_dict({"model_arch": arch})
        assert loaded_m.gla_chunk_size == 32

    model = trainers.build_model(exp, feature_dim=16)
    assert model.use_transient_stream is True
    assert model.use_acoustic_novelty is True
    assert model.beat_transition_head is True
    model.eval()
    inputs_mert = _make_inputs(batch_size=1, n_beats=16, feature_dim=16)
    with torch.no_grad():
        logits, aux = model.forward_with_aux(inputs_mert)
    assert logits.shape == (1, 16, constants.N_SLOTS)
    assert aux is not None and aux["beat_transition_logits"].shape == (1, 16)

    logmel_m = arch_families.build_arch_model(
        arch,
        **_small_kwargs(
            arch,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_LOGMEL,
            n_frames_per_beat=constants.N_FRAMES_PER_BEAT,
            use_transient_stream=True,
            use_acoustic_novelty=True,
        ),
    ).eval()
    inputs_logmel = _make_inputs(
        batch_size=1,
        n_beats=16,
        audio_feature_type=ddcl_constants.AUDIO_FEATURE_LOGMEL,
    )
    with torch.no_grad():
        lm_logits, _ = logmel_m.forward_with_aux(inputs_logmel)
    assert lm_logits.shape == (1, 16, constants.N_SLOTS)
    assert torch.isfinite(lm_logits).all()


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_STAGE1_AXIAL_2D,
        arch_families.ARCH_STAGE1_SELECTIVE_SSM,
    ],
)
def test_192d_6l_parameter_and_memory_budget(arch: str) -> None:
    """Verify ~8-16M param budget at d_model=192, n_layers=6 and <10 GiB T4 / <18 GiB L4 fit."""
    model = arch_families.build_arch_model(
        arch,
        d_model=192,
        n_heads=6,
        n_layers=6,
        use_audio_context=True,
        use_transient_stream=True,
        use_acoustic_novelty=True,
        subbeat_skip_multiscale=True,
        subbeat_skip_film=True,
        beat_aux_head=True,
        hold_event_head=True,
        beat_vocab_size=126,
        beat_cardinality_head=True,
        beat_transition_head=True,
    )
    n_params = sum(p.numel() for p in model.parameters())
    assert 8_000_000 <= n_params <= 16_000_000

    # Conservative bf16 weights + AdamW fp32 states (16 bytes/param) + B=4, T=1024 budget.
    static_gb = (n_params * 16.0) / (1024.0**3)
    # Peak activation upper bound for (B=4, T=1024, F=24, d=192) across 6 layers in bf16.
    est_act_gb = (
        (4.0 * 1024.0 * 24.0 * 192.0 * 2.0 * 32.0) / (1024.0**3)
        if arch == arch_families.ARCH_STAGE1_AXIAL_2D
        else (4.0 * 1024.0 * 384.0 * 16.0 * 4.0 * 6.0) / (1024.0**3)
    )
    assert static_gb + est_act_gb < 10.0

    # Smoke test 512-beat CPU forward latency on small config.
    small_m = arch_families.build_arch_model(
        arch, **_small_kwargs(arch, beat_transition_head=True)
    ).eval()
    inputs_512 = _make_inputs(batch_size=1, n_beats=512, feature_dim=16)
    with torch.no_grad():
        t0 = time.perf_counter()
        logits_512, aux_512 = small_m.forward_with_aux(inputs_512)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert logits_512.shape == (1, 512, constants.N_SLOTS)
    assert aux_512 is not None and aux_512["beat_transition_logits"].shape == (1, 512)
    assert elapsed_ms < 5000.0
