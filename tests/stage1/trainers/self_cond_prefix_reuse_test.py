from __future__ import annotations

import random
from unittest import mock

import pytest
import torch

from stepcovnet.stage1 import config
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.models.families import conformer_blocks
from stepcovnet.stage1.trainers import loss_step, model_builder, step_exec
from tests.stage1._arch_families_helpers import _make_inputs


def _experiment(arch: str, *, self_cond_prob: float) -> config.ItgptExperimentConfig:
    return config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            n_frames_per_beat=24,
            max_beats=64,
        ),
        model=config.ItgptModelConfig(
            model_arch=arch,
            d_model=16,
            n_heads=2,
            n_enc_layers=3,
            conformer_interval=3,
            gla_chunk_size=4,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            use_audio_context=True,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=0.0,
        ),
        run=config.ItgptRunConfig(epoch=1, steps_per_epoch=2),
    )


def _build_callables(
    exp: config.ItgptExperimentConfig, mdl: torch.nn.Module, **kwargs: object
) -> tuple[loss_step.LossFlags, loss_step.CompiledStepCallables, dict[str, object]]:
    crit = models.ItgptPlacementLoss()
    flags = loss_step.compute_loss_flags(exp)
    bufs = loss_step.build_criterion_buffers(crit, mdl)
    callables = loss_step.build_step_callables(
        mdl,
        crit,
        flags,
        target_device=kwargs.pop("target_device", torch.device("cpu")),  # type: ignore[arg-type]
        eval_model=mdl,
        forward_logits_fn=mdl.forward_logits,
        forward_aux_fn=mdl.forward_with_aux,
        forward_hold_fn=None,
        buffers=bufs,
        **kwargs,  # type: ignore[arg-type]
    )
    return flags, callables, bufs


def _batch() -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    inputs = _make_inputs(batch_size=2, n_beats=8, feature_dim=16)
    inputs["beat_mask"] = torch.ones(2, 8, dtype=torch.bool)
    slots = torch.zeros(2, 8, 48)
    slots[:, ::2, 3] = 1.0
    return inputs, slots, torch.ones(2, 8)


def test_compile_placement_blocks_includes_bigla_and_deltanet_keeps_keys() -> None:
    bigla = model_builder.build_model(
        _experiment("bigla_conformer", self_cond_prob=0.0), feature_dim=16
    )
    assert [type(b) for b in bigla.blocks] == [
        conformer_blocks.AdaLNZeroBiGLABlock,
        conformer_blocks.AdaLNZeroBiGLABlock,
        conformer_blocks.AdaLNZeroConformerBlock,
    ]
    keys_before = list(bigla.state_dict().keys())
    compiled: list[tuple[torch.nn.Module, object]] = []

    def _spy(self_mod: torch.nn.Module, *args: object, **kwargs: object) -> None:
        del args
        compiled.append((self_mod, kwargs.get("dynamic")))

    with mock.patch.object(torch.nn.Module, "compile", autospec=True, side_effect=_spy):
        model_builder.compile_placement_blocks(bigla)
    compiled_mods = [m for m, _ in compiled]
    assert all(b in compiled_mods for b in bigla.blocks)
    assert all(d_ is None for _m, d_ in compiled)

    delta = model_builder.build_model(
        _experiment("deltanet_conformer", self_cond_prob=0.0), feature_dim=16
    )
    assert isinstance(delta.blocks[0], conformer_blocks.AdaLNZeroBiDeltaBlock)
    compiled.clear()
    with mock.patch.object(torch.nn.Module, "compile", autospec=True, side_effect=_spy):
        model_builder.compile_placement_blocks(delta)
    compiled_mods = [m for m, _ in compiled]
    assert delta.blocks[0] not in compiled_mods
    assert delta.blocks[0].conv in compiled_mods
    assert delta.blocks[0].ffn in compiled_mods
    assert delta.blocks[1] not in compiled_mods
    assert delta.blocks[1].conv in compiled_mods
    assert delta.blocks[1].ffn in compiled_mods
    assert delta.blocks[2] in compiled_mods
    assert all(d_ is None for _m, d_ in compiled)

    # Real (lazy) in-place compile must not rename or drop any checkpoint key.
    model_builder.compile_placement_blocks(bigla)
    assert list(bigla.state_dict().keys()) == keys_before


def test_self_cond_step_encodes_prefix_once_with_exact_loss_and_grad_parity() -> None:
    exp = _experiment("bigla_conformer", self_cond_prob=1.0)
    torch.manual_seed(0)
    mdl = model_builder.build_model(exp, feature_dim=16)
    assert mdl.draft_proj is not None
    with torch.no_grad():
        mdl.draft_proj.weight.normal_(0.0, 0.5)  # make the draft actually matter
    mdl.train()
    encode_calls = {"n": 0}
    real_encode = mdl.encode_audio_prefix

    def _counting_encode(inputs: dict[str, torch.Tensor]) -> object:
        encode_calls["n"] += 1
        return real_encode(inputs)

    mdl.encode_audio_prefix = _counting_encode  # type: ignore[method-assign]
    flags, callables, bufs = _build_callables(exp, mdl)
    assert callables.prefix_encode_fn is not None
    inputs, slots, mask = _batch()

    # Reference: legacy two-encode path (no_grad draft + grad main pass).
    with torch.no_grad():
        draft_logits, _ = mdl.forward_with_aux(inputs)
    draft_probs, beat_lw = callables.self_cond_step_fn(draft_logits, inputs)
    logits, aux = mdl.forward_with_aux(inputs, draft_probs=draft_probs)
    loss_ref = callables.loss_from_outputs_fn(
        logits, aux, slots, mask, None, None, None, beat_lw
    )
    loss_ref.backward()
    grads_ref = {
        n: p.grad.clone() for n, p in mdl.named_parameters() if p.grad is not None
    }
    assert encode_calls["n"] == 2
    mdl.zero_grad(set_to_none=True)
    encode_calls["n"] = 0

    loss_new = step_exec.compute_batch_loss(
        inputs=inputs,
        slots=slots,
        mask=mask,
        hold_slots=None,
        teacher_probs=None,
        teacher_mask=None,
        flags=flags,
        callables=callables,
        buffers=bufs,
        target_device=torch.device("cpu"),
        is_tpu=False,
        amp_dtype=None,
        self_cond_rng=random.Random(0),
        forward_and_loss_holder=[None],
    )
    loss_new.backward()
    assert encode_calls["n"] == 1
    assert torch.allclose(loss_new, loss_ref, atol=1e-6, rtol=0.0)
    grads_new = {n: p.grad for n, p in mdl.named_parameters() if p.grad is not None}
    assert grads_new.keys() == grads_ref.keys()
    for name, grad_ref in grads_ref.items():
        torch.testing.assert_close(grads_new[name], grad_ref, atol=1e-6, rtol=1e-5)
    # The shared prefix must carry grad into the encoder (not detached).
    assert float(mdl.pool24.weight.grad.abs().sum()) > 0.0  # type: ignore[union-attr]
    assert float(mdl.draft_proj.weight.grad.abs().sum()) > 0.0  # type: ignore[union-attr]


def test_single_encode_with_and_without_self_cond_and_hooks_off_when_disabled() -> None:
    exp = _experiment("bigla_conformer", self_cond_prob=1.0)
    mdl = model_builder.build_model(exp, feature_dim=16)
    mdl.train()
    inputs, slots, mask = _batch()
    calls = {"n": 0}
    real_encode = mdl.encode_audio_prefix

    def _counting_encode(batch: dict[str, torch.Tensor]) -> object:
        calls["n"] += 1
        return real_encode(batch)

    mdl.encode_audio_prefix = _counting_encode  # type: ignore[method-assign]
    flags, callables, bufs = _build_callables(exp, mdl)
    step_exec.compute_batch_loss(
        inputs=inputs,
        slots=slots,
        mask=mask,
        hold_slots=None,
        teacher_probs=None,
        teacher_mask=None,
        flags=flags,
        callables=callables,
        buffers=bufs,
        target_device=torch.device("cpu"),
        is_tpu=False,
        amp_dtype=None,
        self_cond_rng=random.Random(0),
        forward_and_loss_holder=[None],
    )
    # rng draw < 1.0 -> self-cond on; draw forced off -> plain single forward.
    assert calls["n"] == 1
    calls["n"] = 0
    flags_off = flags.__class__(**{**flags.__dict__, "self_cond_prob": 0.0})
    step_exec.compute_batch_loss(
        inputs=inputs,
        slots=slots,
        mask=mask,
        hold_slots=None,
        teacher_probs=None,
        teacher_mask=None,
        flags=flags_off,
        callables=callables,
        buffers=bufs,
        target_device=torch.device("cpu"),
        is_tpu=False,
        amp_dtype=None,
        self_cond_rng=random.Random(0),
        forward_and_loss_holder=[None],
    )
    assert calls["n"] == 1

    off_exp = _experiment("bigla_conformer", self_cond_prob=0.0)
    off_mdl = model_builder.build_model(off_exp, feature_dim=16)
    _, off_callables, _ = _build_callables(off_exp, off_mdl)
    assert off_callables.prefix_encode_fn is None
    assert off_callables.forward_from_prefix_fn is None


def test_cuda_loss_tail_compiled_only_when_requested() -> None:
    exp = _experiment("bigla_conformer", self_cond_prob=1.0)
    mdl = model_builder.build_model(exp, feature_dim=16)
    with mock.patch.object(
        torch, "compile", side_effect=lambda fn, **_: fn, autospec=True
    ) as spy:
        _build_callables(exp, mdl, target_device=torch.device("cuda"))
        assert spy.call_count == 0
        _build_callables(
            exp, mdl, target_device=torch.device("cuda"), compile_cuda_loss=True
        )
        assert spy.call_count == 1
        assert spy.call_args.kwargs == {"dynamic": None}
        _build_callables(exp, mdl, compile_cuda_loss=True)  # cpu: never compiled
        assert spy.call_count == 1


@pytest.mark.parametrize("arch", ["bigla_conformer", "conformer"])
def test_prefix_hooks_exposed_only_with_draft_proj(arch: str) -> None:
    exp = _experiment(arch, self_cond_prob=0.0)
    mdl = model_builder.build_model(exp, feature_dim=16)
    _, callables, _ = _build_callables(exp, mdl)
    assert callables.prefix_encode_fn is None
