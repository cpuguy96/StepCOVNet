from __future__ import annotations

import contextlib
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import runtime
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, global_style, trainers
from stepcovnet.stage1.evaluation import types as s1_eval_types
from stepcovnet.stage1.models import families as arch_families

MODERN_SIX_ARCHES = (
    arch_families.ARCH_UNET_DELTANET,
    arch_families.ARCH_DELTANET_CONFORMER,
    arch_families.ARCH_STAGE1_AXIAL_2D,
    arch_families.ARCH_BIGLA_CONFORMER,
    arch_families.ARCH_CONFORMER,
    arch_families.ARCH_STAGE1_SELECTIVE_SSM,
)


def _small_kwargs(arch: str) -> dict[str, object]:
    """Return tiny deterministic constructor kwargs for a Stage-1 modern family."""
    base: dict[str, object] = {
        "feature_dim": 16,
        "cnn_hidden": 8,
        "cond_dim": 16,
        "dropout_rate": 0.0,
        "drop_path_rate": 0.0,
        "use_audio_context": True,
    }
    if arch == arch_families.ARCH_UNET_DELTANET:
        return {
            **base,
            "d_sub24": 16,
            "d_sub6": 24,
            "d_beat": 32,
            "n_heads": 2,
            "n_layers": 2,
            "gla_chunk_size": 16,
        }
    return {
        **base,
        "d_model": 32,
        "n_heads": 2,
        "n_layers": 2,
        "d_skip": 16,
    }


def test_subdivision_groups_partition_48_slots() -> None:
    """Subdivision index groups are disjoint and cover all 48 beat slots."""
    groups = global_style.build_subdivision_index_groups()
    assert len(groups) == 6
    seen: list[int] = []
    for grp in groups:
        assert len(grp) > 0
        seen.extend(grp)
    assert len(seen) == constants.N_SLOTS
    assert set(seen) == set(range(constants.N_SLOTS))

    with pytest.raises(ValueError, match="n_slots"):
        global_style.build_subdivision_index_groups(24)


def test_global_song_style_refiner_validation() -> None:
    """Constructor rejects invalid dimensions or kernel sizes."""
    with pytest.raises(ValueError, match="d_model"):
        global_style.GlobalSongStyleRefiner(0)
    with pytest.raises(ValueError, match="n_slots"):
        global_style.GlobalSongStyleRefiner(32, n_slots=16)
    with pytest.raises(ValueError, match="kernel_size"):
        global_style.GlobalSongStyleRefiner(32, kernel_size=4)
    with pytest.raises(ValueError, match="hidden_dim"):
        global_style.GlobalSongStyleRefiner(32, hidden_dim=0)


def test_refiner_silent_exact_zero_diff_padding_invariance_and_grads() -> None:
    """Verify exact 0.0 diff on silent beats, padding invariance, and finite grads."""
    torch.manual_seed(17)
    refiner = global_style.GlobalSongStyleRefiner(d_model=32, hidden_dim=24)
    # Force all parameters non-zero (including scale) to test structural gating.
    with torch.no_grad():
        for param in refiner.parameters():
            param.uniform_(-0.35, 0.35)

    bsz, t_real, t_pad = 2, 12, 20
    h_real = torch.randn(bsz, t_real, 32)
    draft_real = torch.randn(bsz, t_real, constants.N_SLOTS)
    mask_real = torch.ones(bsz, t_real, dtype=torch.bool)
    audio_nz_real = torch.ones(bsz, t_real, dtype=torch.bool)
    # Make beats 3 and 7 silent in batch 0, and beat 5 silent in batch 1.
    audio_nz_real[0, 3] = False
    audio_nz_real[0, 7] = False
    audio_nz_real[1, 5] = False

    refiner.eval()
    with torch.no_grad():
        final_short, draft_out_short = refiner(
            h_real, draft_real, mask_real, audio_nz_real
        )
    torch.testing.assert_close(draft_out_short, draft_real, atol=0.0, rtol=0.0)
    # Exact 0.0 diff on silent beats.
    assert float((final_short[0, 3] - draft_real[0, 3]).abs().max()) == 0.0
    assert float((final_short[0, 7] - draft_real[0, 7]).abs().max()) == 0.0
    assert float((final_short[1, 5] - draft_real[1, 5]).abs().max()) == 0.0
    # Non-silent beats actually receive a non-zero global refinement.
    assert float((final_short[0, 0] - draft_real[0, 0]).abs().max()) > 1e-4

    # All-silent song also gives exact 0.0 diff and finite grads.
    all_silent = torch.zeros(bsz, t_real, dtype=torch.bool)
    h_s = h_real.clone().requires_grad_(True)
    d_s = draft_real.clone().requires_grad_(True)
    final_silent, _ = refiner(h_s, d_s, mask_real, all_silent)
    assert float((final_silent - draft_real).abs().max()) == 0.0
    final_silent.square().mean().backward()
    assert h_s.grad is not None and torch.isfinite(h_s.grad).all()
    assert d_s.grad is not None and torch.isfinite(d_s.grad).all()
    for p in refiner.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Tail-padding invariance with arbitrary garbage in padded region.
    h_pad = torch.cat([h_real, torch.randn(bsz, t_pad - t_real, 32) * 25.0], dim=1)
    draft_pad = torch.cat(
        [draft_real, torch.randn(bsz, t_pad - t_real, constants.N_SLOTS) * 25.0], dim=1
    )
    mask_pad = torch.cat(
        [mask_real, torch.zeros(bsz, t_pad - t_real, dtype=torch.bool)], dim=1
    )
    audio_nz_pad = torch.cat(
        [audio_nz_real, torch.ones(bsz, t_pad - t_real, dtype=torch.bool)], dim=1
    )
    with torch.no_grad():
        final_long, _ = refiner(h_pad, draft_pad, mask_pad, audio_nz_pad)
    torch.testing.assert_close(
        final_long[:, :t_real], final_short, atol=1e-5, rtol=1e-5
    )
    assert float((final_long[:, t_real:] - draft_pad[:, t_real:]).abs().max()) == 0.0

    # Empty T=0 edge case.
    empty_h = torch.zeros(1, 0, 32)
    empty_d = torch.zeros(1, 0, constants.N_SLOTS)
    empty_m = torch.zeros(1, 0, dtype=torch.bool)
    ef, ed = refiner(empty_h, empty_d, empty_m, empty_m)
    assert ef.shape == (1, 0, constants.N_SLOTS) and ed.shape == (
        1,
        0,
        constants.N_SLOTS,
    )


def test_refiner_fullgraph_compile_and_two_step_grad_flow() -> None:
    """GlobalSongStyleRefiner compiles fullgraph=True with exact parity and finite grads."""
    torch.manual_seed(29)
    refiner_eager = global_style.GlobalSongStyleRefiner(d_model=32, hidden_dim=24)
    refiner_comp = global_style.GlobalSongStyleRefiner(d_model=32, hidden_dim=24)
    refiner_comp.load_state_dict(refiner_eager.state_dict())

    h_e = torch.randn(2, 16, 32, requires_grad=True)
    d_e = torch.randn(2, 16, constants.N_SLOTS, requires_grad=True)
    h_c = h_e.detach().clone().requires_grad_(True)
    d_c = d_e.detach().clone().requires_grad_(True)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[:, 12:] = False
    audio_nz = torch.ones(2, 16, dtype=torch.bool)
    audio_nz[:, 4] = False

    torch._dynamo.reset()
    explain_out = torch._dynamo.explain(refiner_comp)(h_c, d_c, mask, audio_nz)
    assert explain_out.graph_count == 1
    assert explain_out.break_reasons == []

    torch._dynamo.reset()
    compiled = torch.compile(refiner_comp, backend="aot_eager", fullgraph=True)

    def _forbid_item(self_t: torch.Tensor) -> float:
        del self_t
        raise AssertionError("Compiled GlobalSongStyleRefiner must not call .item()")

    opt_e = torch.optim.AdamW(refiner_eager.parameters(), lr=1e-2)
    opt_c = torch.optim.AdamW(refiner_comp.parameters(), lr=1e-2)
    targets = torch.zeros(2, 16, constants.N_SLOTS)
    targets[:, 0, 0] = 1.0
    targets[:, 2, 12] = 1.0

    for _ in range(2):
        opt_e.zero_grad(set_to_none=True)
        opt_c.zero_grad(set_to_none=True)
        out_e, draft_e = refiner_eager(h_e, d_e, mask, audio_nz)
        with mock.patch.object(torch.Tensor, "item", new=_forbid_item):
            out_c, draft_c = compiled(h_c, d_c, mask, audio_nz)
        torch.testing.assert_close(out_c, out_e, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(draft_c, draft_e, atol=1e-5, rtol=1e-5)

        loss_e = torch.nn.functional.binary_cross_entropy_with_logits(out_e, targets)
        loss_c = torch.nn.functional.binary_cross_entropy_with_logits(out_c, targets)
        loss_e.backward()
        loss_c.backward()
        opt_e.step()
        opt_c.step()

    for (name_e, p_e), (_, p_c) in zip(
        refiner_eager.named_parameters(),
        refiner_comp.named_parameters(),
        strict=True,
    ):
        assert p_e.grad is not None and p_c.grad is not None, name_e
        assert torch.isfinite(p_e.grad).all() and torch.isfinite(p_c.grad).all()
        assert float(p_e.grad.abs().max()) > 0.0, f"zero grad for {name_e}"
        torch.testing.assert_close(p_c, p_e, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arch", MODERN_SIX_ARCHES)
def test_modern_six_families_global_song_style_contract(arch: str) -> None:
    """All 6 modern families wire GlobalSongStyleRefiner cleanly with exact invariance."""
    torch.manual_seed(42)
    kwargs = dict(_small_kwargs(arch))
    kwargs["cnn_hidden"] = 4
    kwargs["cond_dim"] = 8
    kwargs["n_layers"] = 2
    if arch == arch_families.ARCH_UNET_DELTANET:
        kwargs.update(
            {
                "d_sub24": 8,
                "d_sub6": 12,
                "d_beat": 16,
                "conformer_interval": 2,
                "gla_chunk_size": 4,
            }
        )
    else:
        kwargs["d_model"] = 16
        kwargs["d_skip"] = 8
        if arch in (
            arch_families.ARCH_DELTANET_CONFORMER,
            arch_families.ARCH_BIGLA_CONFORMER,
            arch_families.ARCH_STAGE1_AXIAL_2D,
        ):
            kwargs["conformer_interval"] = 2
            kwargs["gla_chunk_size"] = 4
        elif arch == arch_families.ARCH_STAGE1_SELECTIVE_SSM:
            kwargs["ssm_d_state"] = 4
            kwargs["ssm_chunk_size"] = 4

    base = arch_families.build_arch_model(arch, **kwargs)
    assert base.global_style_refiner is None
    assert base.use_global_song_style is False
    assert "use_global_song_style" not in base.model_config()
    assert not any(k.startswith("global_style_refiner.") for k in base.state_dict())

    styled = arch_families.build_arch_model(arch, use_global_song_style=True, **kwargs)
    assert styled.global_style_refiner is not None
    assert styled.use_global_song_style is True
    cfg = styled.model_config()
    assert cfg["use_global_song_style"] is True

    # Copy shared weights from base and randomize refiner weights (non-zero!).
    styled.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        for name, param in styled.named_parameters():
            if name.startswith("global_style_refiner."):
                param.uniform_(-0.25, 0.25)

    rebuilt = arch_families.build_arch_model(**cfg)  # type: ignore[arg-type]
    rebuilt.load_state_dict(styled.state_dict(), strict=True)
    assert rebuilt.model_config() == cfg

    styled.eval()
    bsz, t_real, t_pad = 1, 8, 16
    zeros_in = {
        "audio": torch.zeros(bsz, t_real, 24, 16),
        "bpm": torch.full((bsz, 1), 132.0),
        "difficulty": torch.full((bsz, 1), 9.0),
        "beat_mask": torch.ones(bsz, t_real, dtype=torch.bool),
    }
    with torch.no_grad():
        z_final, z_aux = styled.forward_with_aux(zeros_in)
    assert z_aux is not None and "draft_slot_logits" in z_aux
    # Exact 0.0 diff vs draft on silent song even with non-zero refiner weights.
    assert float((z_final - z_aux["draft_slot_logits"]).abs().max()) == 0.0

    # Padding invariance with corrupted padded audio.
    real_audio = torch.randn(bsz, t_real, 24, 16)
    in_short = {
        "audio": real_audio,
        "bpm": zeros_in["bpm"],
        "difficulty": zeros_in["difficulty"],
        "beat_mask": torch.ones(bsz, t_real, dtype=torch.bool),
    }
    in_long = {
        "audio": torch.cat(
            [real_audio, torch.full((bsz, t_pad - t_real, 24, 16), 80.0)], dim=1
        ),
        "bpm": zeros_in["bpm"],
        "difficulty": zeros_in["difficulty"],
        "beat_mask": torch.cat(
            [
                torch.ones(bsz, t_real, dtype=torch.bool),
                torch.zeros(bsz, t_pad - t_real, dtype=torch.bool),
            ],
            dim=1,
        ),
    }
    with torch.no_grad():
        s_final, s_aux = styled.forward_with_aux(in_short)
        l_final, l_aux = styled.forward_with_aux(in_long)
    assert s_aux is not None and l_aux is not None
    torch.testing.assert_close(l_final[:, :t_real], s_final, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        l_aux["draft_slot_logits"][:, :t_real],
        s_aux["draft_slot_logits"],
        atol=1e-4,
        rtol=1e-4,
    )

    # Fullgraph torch.compile succeeds.
    try:
        torch._dynamo.reset()
        compiled_fn = torch.compile(
            styled.forward_with_aux, backend="eager", fullgraph=True
        )
        with torch.no_grad():
            c_final, c_aux = compiled_fn(in_short)
        assert c_aux is not None and "draft_slot_logits" in c_aux
        torch.testing.assert_close(c_final, s_final, atol=1e-5, rtol=1e-5)
    finally:
        torch._dynamo.reset()


def test_config_and_trainer_warmstart_and_tpu_full_step() -> None:
    """Config round-trip, unsupported-arch guard, warmstart, and TPU loss compile."""
    default_m = config.ItgptModelConfig()
    default_r = config.ItgptRunConfig()
    assert default_m.use_global_song_style is False
    assert default_r.draft_slot_loss_weight == pytest.approx(0.30)

    with pytest.raises(ValueError, match="draft_slot_loss_weight"):
        config.ItgptRunConfig(draft_slot_loss_weight=-0.01)

    for bad_arch in (
        constants.MODEL_ARCH_ITGPT,
        constants.MODEL_ARCH_ITGPT_V2,
        constants.MODEL_ARCH_SUBBEAT_UNET_BIGRU,
        constants.MODEL_ARCH_UNET_BIGLA,
    ):
        bad_exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
                n_frames_per_beat=24,
            ),
            model=config.ItgptModelConfig(
                model_arch=bad_arch,
                use_global_song_style=True,
            ),
        )
        with pytest.raises(ValueError, match="use_global_song_style"):
            trainers.build_model(bad_exp, feature_dim=16)

    # Verify warmstart + TPU compiled training path with draft_slot_loss_weight=0.30.
    slots = np.zeros((16, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    slots[2, 12] = 1.0
    charts = [
        ddcl_datasets.DdclChart(
            song_key=f"bundle/s_{idx}",
            difficulty="challenge",
            meter=10,
            beat_audio=np.full((16, 24, 16), 0.25, dtype=np.float16),
            stream=np.full((16, ddcl_constants.STREAM_DIM), 140.0, dtype=np.float32),
            slots=slots,
            memlen=0,
        )
        for idx in range(2)
    ]
    report = mock.create_autospec(s1_eval_types.Slot48EvalReport, instance=True)
    report.f1_at_05 = 0.50
    report.f1_max = 0.55
    report.best_threshold = 0.45
    report.as_dict.return_value = {"f1_at_05": 0.50, "f1_max": 0.55}

    fake_tpu = mock.create_autospec(torch.device, instance=True)
    fake_tpu.type = "tpu"
    cpu_dev = torch.device("cpu")
    orig_to = torch.nn.Module.to
    orig_tensor_to = torch.Tensor.to
    orig_move_batch = trainers._move_batch
    orig_zeros = torch.zeros

    def _cpu_to(self_mod, *args, **kwargs):
        new_args = [cpu_dev if a is fake_tpu else a for a in args]
        if kwargs.get("device") is fake_tpu:
            kwargs["device"] = cpu_dev
        return orig_to(self_mod, *new_args, **kwargs)

    def _cpu_tensor_to(self_tensor, *args, **kwargs):
        new_args = [cpu_dev if a is fake_tpu else a for a in args]
        if kwargs.get("device") is fake_tpu:
            kwargs["device"] = cpu_dev
        return orig_tensor_to(self_tensor, *new_args, **kwargs)

    def _tpu_sim_move_batch(batch, device, *, audio_dtype=None):
        target = cpu_dev if device is fake_tpu else device
        return orig_move_batch(batch, target, audio_dtype=audio_dtype)

    def _cpu_zeros(*args, **kwargs):
        if kwargs.get("device") is fake_tpu:
            kwargs["device"] = cpu_dev
        return orig_zeros(*args, **kwargs)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        # Save a baseline checkpoint without global_style_refiner to test warmstart.
        base_exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path=str(tmp_path / "missing.json"),
                audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
                n_frames_per_beat=24,
                max_beats=constants.CHUNK_ALIGN,
            ),
            model=config.ItgptModelConfig(
                model_arch="deltanet_conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                gla_chunk_size=16,
                dropout_rate=0.0,
                use_global_song_style=False,
            ),
        )
        base_model = trainers.build_model(base_exp, feature_dim=16)
        init_ckpt = tmp_path / "base.pt"
        trainers.save_checkpoint(base_model, init_ckpt, extra={"epoch": 1})

        styled_exp = config.ItgptExperimentConfig(
            dataset=base_exp.dataset,
            model=config.ItgptModelConfig(
                model_arch="deltanet_conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                gla_chunk_size=16,
                dropout_rate=0.0,
                use_global_song_style=True,
            ),
            run=config.ItgptRunConfig(
                epoch=1,
                steps_per_epoch=3,
                validation_steps=1,
                eval_slot_f1_every=1,
                clipnorm=1.0,
                draft_slot_loss_weight=0.30,
                init_weights_path=str(init_ckpt),
                model_output_dir=str(tmp_path / "styled_out"),
            ),
        )
        compiled_names: list[str] = []

        def _spy_compile(fn, target_device):
            del target_device
            compiled_names.append(getattr(fn, "__name__", type(fn).__name__))
            return fn

        with (
            mock.patch.object(
                runtime, "resolve_device", return_value=fake_tpu, autospec=True
            ),
            mock.patch.object(
                runtime,
                "prepare_model_for_tpu",
                side_effect=lambda m, d: m,
                autospec=True,
            ),
            mock.patch.object(
                runtime,
                "compile_for_device",
                side_effect=lambda m, d, **kw: m,
                autospec=True,
            ),
            mock.patch.object(
                trainers,
                "_compile_tpu_callable",
                side_effect=_spy_compile,
                autospec=True,
            ),
            mock.patch.object(
                runtime,
                "autocast_context",
                side_effect=lambda d, dt: (
                    torch.amp.autocast("cpu", dtype=dt)
                    if dt is not None
                    else contextlib.nullcontext()
                ),
                autospec=True,
            ),
            mock.patch.object(
                runtime, "clip_grad_norm", wraps=runtime.clip_grad_norm, autospec=True
            ),
            mock.patch.object(
                runtime,
                "optimizer_step",
                side_effect=lambda opt, d, **kw: opt.step(),
                autospec=True,
            ),
            mock.patch.object(runtime, "mark_step", autospec=True),
            mock.patch.object(runtime, "synchronize", autospec=True),
            mock.patch.object(
                torch.nn.Module, "to", autospec=True, side_effect=_cpu_to
            ),
            mock.patch.object(torch.Tensor, "to", new=_cpu_tensor_to),
            mock.patch.object(
                trainers, "_move_batch", side_effect=_tpu_sim_move_batch, autospec=True
            ),
            mock.patch.object(torch, "zeros", side_effect=_cpu_zeros, autospec=True),
            mock.patch(
                "stepcovnet.stage1.trainers.datasets.load_split_charts",
                return_value=charts,
                autospec=True,
            ),
            mock.patch(
                "stepcovnet.stage1.trainers.evaluation.evaluate_slot48",
                return_value=report,
                autospec=True,
            ),
            mock.patch(
                "stepcovnet.stage1.trainers.evaluation.report_as_dict",
                side_effect=lambda r, *, weights: {
                    **r.as_dict(),
                    "weights": weights,
                },
                autospec=True,
            ),
        ):
            trainers.train_placement(styled_exp, device="tpu")

        assert "_forward_and_loss" in compiled_names
        assert "_loss_from_outputs" in compiled_names
        last_ckpt = tmp_path / "styled_out" / trainers.LAST_CHECKPOINT_FILENAME
        assert last_ckpt.is_file()
        reloaded = trainers.load_placement_model(last_ckpt)
        assert reloaded.model_config()["use_global_song_style"] is True
        assert reloaded.global_style_refiner is not None
        # Scale should have updated from 0.0 during training.
        assert float(reloaded.global_style_refiner.scale.abs().max()) > 0.0


def test_draft_slot_loss_fullgraph_compile_and_parity() -> None:
    """Draft-slot BCE auxiliary loss compiles fullgraph=True without .item() calls."""
    torch.manual_seed(37)
    bsz, n_beats = 2, 16
    draft_logits_e = (
        torch.randn(bsz, n_beats, constants.N_SLOTS) * 0.5
    ).requires_grad_(True)
    draft_logits_c = draft_logits_e.detach().clone().requires_grad_(True)
    targets = torch.zeros(bsz, n_beats, constants.N_SLOTS)
    targets[:, 0, 0] = 1.0
    targets[:, 3, 12] = 1.0
    mask = torch.ones(bsz, n_beats)
    mask[:, 12:] = 0.0
    grid_w = torch.ones(1, 1, constants.N_SLOTS)

    def _draft_loss_fn(
        draft_logits: torch.Tensor,
        tgt: torch.Tensor,
        msk: torch.Tensor,
        gw: torch.Tensor,
    ) -> torch.Tensor:
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            draft_logits.float(), tgt.float(), reduction="none"
        )
        per_beat = (bce * gw).mean(dim=-1)
        m_fp32 = msk.float()
        return 0.30 * (per_beat * m_fp32).sum() / torch.clamp(m_fp32.sum(), min=1.0)

    eager_loss = _draft_loss_fn(draft_logits_e, targets, mask, grid_w)
    eager_loss.backward()

    torch._dynamo.reset()
    explain_out = torch._dynamo.explain(_draft_loss_fn)(
        draft_logits_c, targets, mask, grid_w
    )
    assert explain_out.graph_count == 1
    assert explain_out.break_reasons == []

    torch._dynamo.reset()
    compiled_fn = torch.compile(_draft_loss_fn, backend="aot_eager", fullgraph=True)

    def _forbid_item(self_t: torch.Tensor) -> float:
        del self_t
        raise AssertionError("Compiled draft loss must not call .item()")

    with mock.patch.object(torch.Tensor, "item", new=_forbid_item):
        comp_loss = compiled_fn(draft_logits_c, targets, mask, grid_w)
    comp_loss.backward()

    torch.testing.assert_close(comp_loss, eager_loss, atol=1e-5, rtol=1e-5)
    assert draft_logits_e.grad is not None and draft_logits_c.grad is not None
    torch.testing.assert_close(
        draft_logits_c.grad, draft_logits_e.grad, atol=1e-5, rtol=1e-5
    )
