from __future__ import annotations

import pathlib

import pytest
import torch
from torch import nn

from stepcovnet.stage2 import constants, rloo_lora
from stepcovnet.stage2.models.families import gla as gla_model
from stepcovnet.stage2.models.families import k4_itgpt_model


def _build_tiny_k4_itgpt() -> k4_itgpt_model.K4StreamItgptSelectionModel:
    torch.manual_seed(0)
    model = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=8,
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=16,
        d_model=32,
        n_heads=4,
        stream_heads=2,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=1,
        ff_mult=2,
        dropout=0.0,
        use_rvq=False,
    )
    model.eval()
    return model


def _build_tiny_k4_deltanet() -> gla_model.K4StreamGlaSelectionModel:
    torch.manual_seed(0)
    model = gla_model.K4StreamGlaSelectionModel(
        aux_dim=8,
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=16,
        d_model=32,
        n_heads=4,
        stream_heads=2,
        n_layers=2,
        gla_chunk_size=8,
        local_every=2,
        ff_mult=2,
        dropout=0.0,
        use_rvq=False,
        use_deltanet=True,
    )
    model.eval()
    return model


@pytest.mark.parametrize("family", ["k4_itgpt", "k4_deltanet"])
def test_lora_subclass_disable_exact_and_deltanet_active(family: str) -> None:
    model = (
        _build_tiny_k4_itgpt() if family == "k4_itgpt" else _build_tiny_k4_deltanet()
    )
    prev_tok = torch.randint(0, 256, (2, 12))
    aux = torch.randn(2, 12, 8)
    vm = torch.ones(2, 12, dtype=torch.bool)
    with torch.no_grad():
        base_logits = model(prev_tok, aux, valid_mask=vm, return_future=False)["logits"]

    adapters = rloo_lora.inject_lora(model, r=4, alpha=8.0, dropout=0.0)
    assert len(adapters) > 0
    for ad in adapters:
        assert isinstance(ad, nn.Module)
        assert not isinstance(ad, nn.Linear)
    for head in model.heads:
        assert isinstance(head, gla_model.K4EquivariantHead)
        assert not head.orbit_weight.requires_grad

    stats = rloo_lora.lora_param_stats(model)
    assert 0 < int(stats["trainable"]) < int(stats["total"])

    with torch.no_grad():
        init_logits = model(prev_tok, aux, valid_mask=vm, return_future=False)["logits"]
    assert torch.max(torch.abs(init_logits - base_logits)).item() < 1e-6

    with torch.no_grad():
        for ad in adapters:
            ad.lora_b.fill_(0.05)
        active_logits = model(prev_tok, aux, valid_mask=vm, return_future=False)[
            "logits"
        ]
    assert torch.max(torch.abs(active_logits - base_logits)).item() > 1e-4

    with torch.no_grad(), rloo_lora.disable_lora(model, adapters):
        ref_logits = model(prev_tok, aux, valid_mask=vm, return_future=False)["logits"]
    assert torch.max(torch.abs(ref_logits - base_logits)).item() < 1e-6

    merged_sd = rloo_lora.merge_and_state_dict(model, adapters)
    fresh = (
        _build_tiny_k4_itgpt() if family == "k4_itgpt" else _build_tiny_k4_deltanet()
    )
    fresh.load_state_dict(merged_sd, strict=True)
    with torch.no_grad():
        merged_logits = fresh(prev_tok, aux, valid_mask=vm, return_future=False)[
            "logits"
        ]
    assert torch.max(torch.abs(merged_logits - active_logits)).item() < 1e-5

    lora_sd = rloo_lora.lora_state_dict(model, adapters)
    assert lora_sd
    assert all("lora_a" in k or "lora_b" in k for k in lora_sd)


def test_lora_orbit_head_opt_in_and_disable_exact() -> None:
    model = _build_tiny_k4_itgpt()
    prev_tok = torch.randint(0, 256, (2, 8))
    aux = torch.randn(2, 8, 8)
    with torch.no_grad():
        base_logits = model(prev_tok, aux, return_future=False)["logits"]

    adapters = rloo_lora.inject_lora(model, r=4, alpha=8.0, dropout=0.0, lora_head=True)
    head_wrap = model.heads[0]
    assert isinstance(head_wrap, rloo_lora.LoRAOrbitHead)
    assert not head_wrap.base.orbit_weight.requires_grad
    assert head_wrap.lora_head_a.requires_grad
    assert head_wrap.lora_head_b.requires_grad

    with torch.no_grad():
        head_wrap.lora_head_b.fill_(0.05)
        active = model(prev_tok, aux, return_future=False)["logits"]
    assert torch.max(torch.abs(active - base_logits)).item() > 1e-4

    with torch.no_grad(), rloo_lora.disable_lora(model, adapters):
        disabled = model(prev_tok, aux, return_future=False)["logits"]
    assert torch.max(torch.abs(disabled - base_logits)).item() < 1e-6

    merged_sd = rloo_lora.merge_and_state_dict(model, adapters)
    fresh = _build_tiny_k4_itgpt()
    fresh.load_state_dict(merged_sd, strict=True)
    with torch.no_grad():
        merged_logits = fresh(prev_tok, aux, return_future=False)["logits"]
    assert torch.max(torch.abs(merged_logits - active)).item() < 1e-5


def _load_train_selection_rloo_module():
    import importlib.util

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    script = repo_root / "scripts" / "train_selection_rloo.py"
    spec = importlib.util.spec_from_file_location("train_selection_rloo_mod", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_selection_rloo_step0_kl_zero_with_dropout() -> None:
    mod = _load_train_selection_rloo_module()
    torch.manual_seed(0)
    m = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=8,
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=16,
        d_model=32,
        n_heads=4,
        stream_heads=2,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=1,
        ff_mult=2,
        dropout=0.3,
        use_rvq=False,
    )
    m.train()
    ads = rloo_lora.inject_lora(m, r=4, alpha=8.0, dropout=0.3)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    prev = torch.randint(0, 256, (2, 12))
    tgt = torch.randint(0, 256, (2, 12))
    aux = torch.randn(2, 12, 8)
    vm = torch.ones(2, 12, dtype=torch.bool)
    beats = torch.arange(12, dtype=torch.float64).unsqueeze(0).expand(2, 12) * 0.25
    times = beats * 0.5
    st = mod.rloo_train_step(
        m,
        ads,
        prev_tokens=prev,
        targets=tgt,
        aux=aux,
        step_aux=aux,
        valid_mask=vm,
        beats=beats,
        times=times,
        optimizer=opt,
        group_size=4,
        chunk_len=12,
        temp=1.0,
        beta_kl=0.05,
        lambda_ce=0.10,
    )
    assert st["kl"] == 0.0, f"expected kl==0.0 got {st['kl']}"
    assert st["viol"] == 0.0 and m.training


def test_train_selection_rloo_cli_blocks_blind_ood() -> None:
    from stepcovnet.e2e_eval import ood_firewall

    mod = _load_train_selection_rloo_module()
    with pytest.raises(ood_firewall.BlindOODFirewallError, match="Blind OOD firewall"):
        mod.main(
            [
                "--config",
                "data/ood_multigenre/cfg.json",
                "--init_weights",
                "best_ema.pt",
                "--out_dir",
                "out_tmp",
                "--device",
                "cpu",
            ]
        )
