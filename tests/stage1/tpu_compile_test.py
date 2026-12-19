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
from stepcovnet.stage1 import config, constants, losses, trainers
from stepcovnet.stage1.evaluation import types as eval_types
from stepcovnet.stage1.models import families as arch_families


def _make_synthetic_chart(
    *,
    song_key: str = "bundle/song_tpu",
    n_beats: int = 16,
    with_transient: bool = False,
) -> ddcl_datasets.DdclChart:
    """Create a minimal deterministic DdclChart for TPU compile unit tests."""
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    slots[1, 12] = 1.0
    slots[2, 8] = 1.0
    slots[3, 24] = 1.0
    transient = (
        np.full((n_beats, 24, 32), 0.15, dtype=np.float16) if with_transient else None
    )
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="challenge",
        meter=10,
        beat_audio=np.full((n_beats, 24, 16), 0.25, dtype=np.float16),
        stream=np.full((n_beats, ddcl_constants.STREAM_DIM), 140.0, dtype=np.float32),
        slots=slots,
        memlen=0,
        transient_features=transient,
    )


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("dice_scope", ["all", "fine_subdiv", "subdiv_grouped"])
def test_itgpt_placement_loss_fullgraph_compile_and_parity(
    backend: str,
    dice_scope: str,
) -> None:
    """ItgptPlacementLoss compiles with fullgraph=True and matches eager within 1e-5."""
    torch.manual_seed(7)
    criterion = losses.ItgptPlacementLoss(
        label_smoothing=0.02,
        dice_loss_weight=0.04,
        bce_pos_weight=1.12,
        dice_slot_scope=dice_scope,
        normalize_by_valid_beats=True,
        positive_only_smoothing=True,
        chart_density_loss_weight=0.2,
        beat_count_loss_weight=0.15,
        soft_ece_loss_weight=0.2,
        subdiv_quarter_pos_weight=0.90,
        subdiv_16th_off_pos_weight=1.35,
        subdiv_24th_pos_weight=1.55,
        subdiv_swung16_pos_weight=5.0 if dice_scope == "subdiv_grouped" else 1.0,
        grid_weight_24th=1.5 if dice_scope == "subdiv_grouped" else None,
        grid_weight_swung16=1.0 if dice_scope == "subdiv_grouped" else None,
        subdiv_confusion_neg_weight=2.5 if dice_scope == "subdiv_grouped" else 1.0,
    )

    bsz, n_beats = 2, 16
    logits_eager = (torch.randn(bsz, n_beats, constants.N_SLOTS) * 2.0).requires_grad_(
        True
    )
    logits_comp = logits_eager.detach().clone().requires_grad_(True)
    targets = torch.zeros(bsz, n_beats, constants.N_SLOTS, dtype=torch.float32)
    targets[0, 0, 0] = 1.0
    targets[0, 2, 12] = 1.0
    targets[1, 1, 8] = 1.0
    targets[1, 2, 15] = 1.0
    targets[1, 4, 24] = 1.0
    mask = torch.ones(bsz, n_beats, dtype=torch.float32)
    mask[:, 12:] = 0.0
    beat_lw = torch.where(
        torch.arange(n_beats).unsqueeze(0).expand(bsz, n_beats) % 3 == 0,
        1.5,
        1.0,
    ).float()

    eager_loss = criterion(
        logits_eager,
        targets,
        mask,
        beat_loss_weights=beat_lw,
    )
    eager_loss.backward()

    torch._dynamo.reset()
    explain_out = torch._dynamo.explain(criterion)(
        logits_comp,
        targets,
        mask,
        beat_loss_weights=beat_lw,
        grid_weights_3d=criterion._grid_weights_3d,
        slot_pos_weights_3d=criterion._slot_pos_weights_3d,
        dice_slot_mask_3d=criterion._dice_slot_mask_3d,
        soft_ece_centers_2d=criterion._soft_ece_centers_2d,
    )
    assert explain_out.graph_count == 1
    assert explain_out.break_reasons == []

    torch._dynamo.reset()
    compiled_crit = torch.compile(criterion, backend=backend, fullgraph=True)

    def _forbid_item(self_t: torch.Tensor) -> float:
        del self_t
        raise AssertionError("Compiled loss must not call .item()")

    with mock.patch.object(torch.Tensor, "item", new=_forbid_item):
        comp_loss = compiled_crit(
            logits_comp,
            targets,
            mask,
            beat_loss_weights=beat_lw,
            grid_weights_3d=criterion._grid_weights_3d,
            slot_pos_weights_3d=criterion._slot_pos_weights_3d,
            dice_slot_mask_3d=criterion._dice_slot_mask_3d,
            soft_ece_centers_2d=criterion._soft_ece_centers_2d,
        )
    comp_loss.backward()

    torch.testing.assert_close(comp_loss, eager_loss, atol=1e-5, rtol=1e-5)
    assert logits_eager.grad is not None and logits_comp.grad is not None
    torch.testing.assert_close(
        logits_comp.grad, logits_eager.grad, atol=1e-5, rtol=1e-5
    )

    # Empty targets verify fine_subdiv zero-target gating without graph breaks.
    empty_targets = torch.zeros_like(targets)
    empty_eager = criterion(logits_eager.detach(), empty_targets, mask)
    empty_comp = compiled_crit(logits_comp.detach(), empty_targets, mask)
    torch.testing.assert_close(empty_comp, empty_eager, atol=1e-5, rtol=1e-5)


def test_all_ten_heads_loss_fullgraph_compile_and_parity() -> None:
    """All 10 loss heads (subdiv, aux, hold, vocab, card, trans, KD, R-Drop, SC) compile fullgraph."""
    torch.manual_seed(11)
    bsz, n_beats, k_vocab = 2, 16, 6
    criterion = losses.ItgptPlacementLoss(
        label_smoothing=0.02,
        dice_loss_weight=0.04,
        bce_pos_weight=1.12,
        dice_slot_scope="fine_subdiv",
        normalize_by_valid_beats=True,
        positive_only_smoothing=True,
        chart_density_loss_weight=0.2,
        beat_count_loss_weight=0.15,
        soft_ece_loss_weight=0.2,
        subdiv_quarter_pos_weight=0.90,
        subdiv_16th_off_pos_weight=1.35,
        subdiv_24th_pos_weight=1.55,
    )
    vocab_patterns = torch.zeros((k_vocab + 1, constants.N_SLOTS), dtype=torch.float32)
    vocab_patterns[1, 0] = 1.0
    vocab_patterns[2, 12] = 1.0
    vocab_patterns[3, 8] = 1.0

    def _ten_head_loss(
        logits1: torch.Tensor,
        logits2: torch.Tensor,
        beat_act: torch.Tensor,
        beat_cnt: torch.Tensor,
        hs_logits: torch.Tensor,
        he_logits: torch.Tensor,
        vocab_logits: torch.Tensor,
        card_logits: torch.Tensor,
        trans_logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        hold_targets: torch.Tensor,
        teacher_probs: torch.Tensor,
        teacher_mask: torch.Tensor,
        beat_lw: torch.Tensor,
        grid_w_3d: torch.Tensor,
        pos_w_3d: torch.Tensor,
        dice_m_3d: torch.Tensor,
        ece_c_2d: torch.Tensor,
        v_patterns: torch.Tensor,
    ) -> torch.Tensor:
        trans_w = losses.compute_beat_transition_weights(
            targets, mask, v_patterns, upweight=0.35
        )
        eff_w = beat_lw * trans_w
        base1 = criterion(
            logits1,
            targets,
            mask,
            beat_loss_weights=eff_w,
            grid_weights_3d=grid_w_3d,
            slot_pos_weights_3d=pos_w_3d,
            dice_slot_mask_3d=dice_m_3d,
            soft_ece_centers_2d=ece_c_2d,
        )
        base2 = criterion(
            logits2,
            targets,
            mask,
            beat_loss_weights=eff_w,
            grid_weights_3d=grid_w_3d,
            slot_pos_weights_3d=pos_w_3d,
            dice_slot_mask_3d=dice_m_3d,
            soft_ece_centers_2d=ece_c_2d,
        )
        total = 0.5 * (base1 + base2)
        total = total + 0.15 * losses.compute_beat_aux_loss(
            beat_act, beat_cnt, targets, mask
        )
        total = total + 0.25 * losses.compute_hold_event_loss(
            hs_logits,
            he_logits,
            hold_targets,
            mask,
            grid_weights=grid_w_3d,
            pos_weight=6.0,
            dice_weight=0.25,
            normalize_by_valid_beats=True,
        )
        total = total + losses.compute_beat_vocab_loss(
            vocab_logits,
            logits1,
            targets,
            mask,
            v_patterns,
            vocab_weight=0.25,
            consistency_weight=0.15,
            focal_gamma=1.0,
            transition_upweight=0.35,
            repeat_kl_weight=0.05,
            trans_logits=trans_logits,
            normalize_by_valid_beats=True,
        )
        total = total + 0.20 * losses.compute_beat_cardinality_loss(
            card_logits, targets, mask, normalize_by_valid_beats=True
        )
        total = total + 0.15 * losses.compute_beat_transition_loss(
            trans_logits, targets, mask, v_patterns, normalize_by_valid_beats=True
        )
        total = total + 0.40 * losses.compute_kd_bernoulli_loss(
            logits1,
            teacher_probs,
            teacher_mask,
            temperature=1.0,
            grid_weights=grid_w_3d,
            normalize_by_valid_beats=True,
            targets=targets,
            mask_rare_fn_slots=True,
        )
        total = total + 0.50 * losses.compute_bernoulli_rdrop_kl(
            logits1,
            logits2,
            mask,
            grid_weights=grid_w_3d,
            normalize_by_valid_beats=True,
        )
        return total

    def _make_leaf(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, dtype=torch.float32) * 0.5).requires_grad_(True)

    leaf_shapes = [
        (bsz, n_beats, constants.N_SLOTS),
        (bsz, n_beats, constants.N_SLOTS),
        (bsz, n_beats),
        (bsz, n_beats),
        (bsz, n_beats, constants.N_SLOTS),
        (bsz, n_beats, constants.N_SLOTS),
        (bsz, n_beats, k_vocab + 2),
        (bsz, n_beats, 6),
        (bsz, n_beats),
    ]
    eager_leaves = [_make_leaf(s) for s in leaf_shapes]
    comp_leaves = [t.detach().clone().requires_grad_(True) for t in eager_leaves]

    targets = torch.zeros(bsz, n_beats, constants.N_SLOTS, dtype=torch.float32)
    targets[0, 0, 0] = 1.0
    targets[0, 1, 12] = 1.0
    targets[1, 2, 8] = 1.0
    targets[1, 3, 15] = 1.0
    mask = torch.ones(bsz, n_beats, dtype=torch.float32)
    mask[:, 12:] = 0.0
    hold_targets = torch.zeros(bsz, n_beats, constants.N_SLOTS, 2, dtype=torch.float32)
    hold_targets[0, 0, 0, 0] = 1.0
    hold_targets[0, 2, 0, 1] = 1.0
    teacher_probs = torch.full((bsz, n_beats, constants.N_SLOTS), 0.15)
    teacher_mask = mask.clone()
    beat_lw = torch.full((bsz, n_beats), 1.25, dtype=torch.float32)

    static_args = (
        targets,
        mask,
        hold_targets,
        teacher_probs,
        teacher_mask,
        beat_lw,
        criterion._grid_weights_3d,
        criterion._slot_pos_weights_3d,
        criterion._dice_slot_mask_3d,
        criterion._soft_ece_centers_2d,
        vocab_patterns,
    )

    eager_out = _ten_head_loss(*eager_leaves, *static_args)
    eager_out.backward()

    torch._dynamo.reset()
    explain_ten = torch._dynamo.explain(_ten_head_loss)(*comp_leaves, *static_args)
    assert explain_ten.graph_count == 1
    assert explain_ten.break_reasons == []

    torch._dynamo.reset()
    compiled_fn = torch.compile(_ten_head_loss, backend="aot_eager", fullgraph=True)

    def _forbid_item(self_t: torch.Tensor) -> float:
        del self_t
        raise AssertionError("10-head compiled loss must not call .item()")

    with mock.patch.object(torch.Tensor, "item", new=_forbid_item):
        comp_out = compiled_fn(*comp_leaves, *static_args)
    comp_out.backward()

    torch.testing.assert_close(comp_out, eager_out, atol=1e-5, rtol=1e-5)
    for t_eager, t_comp in zip(eager_leaves, comp_leaves, strict=True):
        assert t_eager.grad is not None and t_comp.grad is not None
        torch.testing.assert_close(t_comp.grad, t_eager.grad, atol=1e-5, rtol=1e-5)


def test_bigla_conformer_transient_novelty_and_loss_fullgraph_compile() -> None:
    """BiGLAConformer + PR#12 transient/novelty + self_cond + 10-head loss compile fullgraph."""
    torch.manual_seed(19)
    model = arch_families.build_arch_model(
        arch_families.ARCH_BIGLA_CONFORMER,
        d_model=16,
        n_heads=2,
        n_layers=2,
        cnn_hidden=4,
        cond_dim=8,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        gla_chunk_size=4,
        conformer_interval=2,
        feature_dim=16,
        use_audio_context=True,
        use_transient_stream=True,
        use_acoustic_novelty=True,
        use_subbeat_skip=True,
        d_skip=8,
        subbeat_skip_multiscale=True,
        subbeat_skip_film=True,
        beat_aux_head=True,
        use_song_progress=True,
        hold_event_head=True,
        beat_vocab_size=6,
        beat_cardinality_head=True,
        beat_transition_head=True,
        self_cond_prob=0.5,
        self_cond_dropout=0.0,
        self_cond_mask_top_ratio=0.4,
    )
    model.set_beat_vocab_patterns(torch.eye(7, constants.N_SLOTS, dtype=torch.float32))
    model.eval()
    criterion = losses.ItgptPlacementLoss(
        dice_loss_weight=0.04,
        dice_slot_scope="fine_subdiv",
        subdiv_16th_off_pos_weight=1.35,
        subdiv_24th_pos_weight=1.55,
    )

    inputs = {
        "audio": torch.randn(1, 8, 24, 16),
        "transient": torch.randn(1, 8, 24, 32),
        "bpm": torch.full((1, 1), 130.0),
        "difficulty": torch.full((1, 1), 10.0),
        "beat_mask": torch.ones(1, 8),
    }
    targets = torch.zeros(1, 8, constants.N_SLOTS)
    targets[0, 0, 0] = 1.0
    mask = torch.ones(1, 8)

    def _full_forward_and_loss(
        inp: dict[str, torch.Tensor],
        tgt: torch.Tensor,
        msk: torch.Tensor,
        grid_w_3d: torch.Tensor,
        pos_w_3d: torch.Tensor,
        dice_m_3d: torch.Tensor,
        ece_c_2d: torch.Tensor,
    ) -> torch.Tensor:
        draft_logits, _ = model.forward_with_aux(inp)
        draft_probs, remasked = (
            arch_families._BaseStage1PlacementModel.build_self_cond_draft_probs(
                draft_logits, inp, dropout_p=0.0, mask_top_ratio=0.4
            )
        )
        assert remasked is not None
        beat_lw = torch.where(remasked, 1.5, 1.0)
        logits, aux = model.forward_with_aux(inp, draft_probs=draft_probs)
        loss = criterion(
            logits,
            tgt,
            msk,
            beat_loss_weights=beat_lw,
            grid_weights_3d=grid_w_3d,
            slot_pos_weights_3d=pos_w_3d,
            dice_slot_mask_3d=dice_m_3d,
            soft_ece_centers_2d=ece_c_2d,
        )
        assert aux is not None
        return loss + 0.1 * losses.compute_beat_aux_loss(
            aux["beat_active_logit"], aux["beat_count_pred"], tgt, msk
        )

    eager_val = _full_forward_and_loss(
        inputs,
        targets,
        mask,
        criterion._grid_weights_3d,
        criterion._slot_pos_weights_3d,
        criterion._dice_slot_mask_3d,
        criterion._soft_ece_centers_2d,
    )
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    try:
        compiled_fn = torch.compile(
            _full_forward_and_loss, backend="eager", fullgraph=True
        )
        comp_val = compiled_fn(
            inputs,
            targets,
            mask,
            criterion._grid_weights_3d,
            criterion._slot_pos_weights_3d,
            criterion._dice_slot_mask_3d,
            criterion._soft_ece_centers_2d,
        )
        assert int(torch._dynamo.utils.counters["stats"]["unique_graphs"]) == 1
        assert len(torch._dynamo.utils.counters["graph_break"]) == 0
        torch.testing.assert_close(comp_val, eager_val, atol=1e-5, rtol=1e-5)
    finally:
        torch._dynamo.reset()


def test_tpu_clip_opt_ema_kernels_fullgraph_compile_and_parity() -> None:
    """Clip-grad-norm, AdamW/Adam, and EMA update kernels compile fullgraph and match eager."""
    torch.manual_seed(23)
    # 1. Gradient clipping parity.
    g_eager = [torch.randn(16, 16) * 3.0, torch.randn(16) * 2.0]
    g_comp = [g.clone() for g in g_eager]
    p_eager = [torch.nn.Parameter(torch.zeros_like(g)) for g in g_eager]
    for p, g in zip(p_eager, g_eager, strict=True):
        p.grad = g
    ref_norm = torch.nn.utils.clip_grad_norm_(p_eager, 1.0)

    torch._dynamo.reset()
    c_clip = torch.compile(
        runtime._clip_grads_by_norm_kernel, backend="aot_eager", fullgraph=True
    )
    with torch.no_grad():
        comp_norm = c_clip(1.0, *g_comp)
    torch.testing.assert_close(comp_norm, ref_norm, atol=1e-5, rtol=1e-5)
    for p, g in zip(p_eager, g_comp, strict=True):
        assert p.grad is not None
        torch.testing.assert_close(g, p.grad, atol=1e-5, rtol=1e-5)

    # 2. AdamW multi-group cosine LR parity.
    p1_ref = torch.nn.Parameter(torch.randn(16, 16))
    p2_ref = torch.nn.Parameter(torch.randn(8))
    p1_ker = torch.nn.Parameter(p1_ref.detach().clone())
    p2_ker = torch.nn.Parameter(p2_ref.detach().clone())
    opt_ref = torch.optim.AdamW(
        [
            {"params": [p1_ref], "lr": 1e-3},
            {"params": [p2_ref], "lr": 3e-3},
        ],
        weight_decay=0.01,
        eps=1e-7,
    )
    lr_ts = [torch.tensor(1e-3), torch.tensor(3e-3)]
    ms = [torch.zeros_like(p1_ker), torch.zeros_like(p2_ker)]
    vs = [torch.zeros_like(p1_ker), torch.zeros_like(p2_ker)]
    steps = [torch.zeros(()), torch.zeros(())]
    c_adam = torch.compile(
        runtime._adam_step_kernel, backend="aot_eager", fullgraph=True
    )
    for step_idx in range(5):
        lr_base = 1e-3 * (0.85**step_idx)
        opt_ref.param_groups[0]["lr"] = lr_base
        opt_ref.param_groups[1]["lr"] = lr_base * 3.0
        lr_ts[0].fill_(lr_base)
        lr_ts[1].fill_(lr_base * 3.0)
        g1, g2 = torch.randn_like(p1_ref), torch.randn_like(p2_ref)
        p1_ref.grad, p2_ref.grad = g1.clone(), g2.clone()
        opt_ref.step()
        with torch.no_grad():
            c_adam(
                True,
                ((1, 0.9, 0.999, 1e-7, 0.01), (1, 0.9, 0.999, 1e-7, 0.01)),
                *lr_ts,
                p1_ker,
                p2_ker,
                g1,
                g2,
                *ms,
                *vs,
                *steps,
            )
    torch.testing.assert_close(p1_ker, p1_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p2_ker, p2_ref, atol=1e-5, rtol=1e-5)

    # 3. EMA update kernel parity.
    sh_eager = [torch.randn(16, 16), torch.randn(8)]
    sh_comp = [s.clone() for s in sh_eager]
    srcs = [torch.randn(16, 16), torch.randn(8)]
    for sh, src in zip(sh_eager, srcs, strict=True):
        sh.mul_(0.99).add_(src, alpha=0.01)
    c_ema = torch.compile(
        runtime._ema_update_kernel, backend="aot_eager", fullgraph=True
    )
    with torch.no_grad():
        c_ema(0.99, *sh_comp, *srcs)
    for s_e, s_c in zip(sh_eager, sh_comp, strict=True):
        torch.testing.assert_close(s_c, s_e, atol=1e-6, rtol=1e-6)


def test_tpu_full_step_cadence_transient_self_cond_and_fallback() -> None:
    """Verify full-step TPU compile path, grad_accum/mark_step cadence, and fallback."""
    charts = [
        _make_synthetic_chart(song_key=f"bundle/s_{i}", n_beats=16, with_transient=True)
        for i in range(2)
    ]
    report = mock.create_autospec(eval_types.Slot48EvalReport, instance=True)
    report.f1_at_05 = 0.55
    report.f1_max = 0.60
    report.best_threshold = 0.45
    report.as_dict.return_value = {"f1_at_05": 0.55, "f1_max": 0.60}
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
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=constants.CHUNK_ALIGN,
                batch_size=1,
                transient_cache_suffix=ddcl_constants.TRANSIENT_CACHE_SUFFIX,
            ),
            model=config.ItgptModelConfig(
                model_arch="bigla_conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                gla_chunk_size=16,
                dropout_rate=0.0,
                use_transient_stream=True,
                use_acoustic_novelty=True,
                beat_aux_head=True,
                self_cond_prob=1.0,
                self_cond_dropout=0.0,
                self_cond_mask_top_ratio=0.4,
            ),
            run=config.ItgptRunConfig(
                epoch=1,
                steps_per_epoch=4,
                validation_steps=1,
                eval_slot_f1_every=1,
                gradient_accumulation_steps=2,
                tpu_sync_every_steps=2,
                clipnorm=1.0,
                use_ema=True,
                beat_aux_loss_weight=0.15,
                self_cond_masked_loss_weight=1.5,
                model_output_dir=str(pathlib.Path(tmpdir) / "tpu_fullstep"),
            ),
        )
        compiled_names: list[str] = []

        def _spy_compile(fn, target_device):
            compiled_names.append(getattr(fn, "__name__", type(fn).__name__))
            if getattr(fn, "__name__", "") == "_forward_and_loss":
                # Simulate a runtime compile failure on step 1 to verify clean fallback.
                def _failing_fused(*args, **kwargs):
                    raise RuntimeError("simulated tpu compile failure")

                return _failing_fused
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
                runtime,
                "clip_grad_norm",
                wraps=runtime.clip_grad_norm,
                autospec=True,
            ) as spy_clip,
            mock.patch.object(
                runtime,
                "optimizer_step",
                side_effect=lambda opt, d, **kw: opt.step(),
                autospec=True,
            ) as spy_opt,
            mock.patch.object(runtime, "mark_step", autospec=True) as spy_mark_step,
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
            trainers.train_placement(exp, device="tpu")

    assert "_forward_and_loss" in compiled_names
    assert "_loss_from_outputs" in compiled_names
    assert "_build_self_cond_step" in compiled_names
    assert "ItgptPlacementLoss" in compiled_names
    # 4 steps with grad_accum=2 -> 2 optimizer/clip steps, sync on steps 2 & 4.
    assert spy_clip.call_count == 2
    assert spy_opt.call_count == 2
    assert spy_mark_step.call_count == 2


def test_optimizer_step_compile_tpu_flag() -> None:
    """Verify compile_tpu=False bypasses compiled AdamW while Stage-1 default enables it."""
    param = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    param.grad = torch.tensor([0.1, 0.2])
    opt = torch.optim.AdamW([param], lr=1e-3)
    fake_tpu = mock.create_autospec(torch.device, instance=True)
    fake_tpu.type = "tpu"

    with (
        mock.patch.object(
            runtime,
            "_try_tpu_compiled_adam_step",
            return_value=True,
            autospec=True,
        ) as spy_compiled,
        mock.patch.object(opt, "step", wraps=opt.step, autospec=True) as spy_eager_step,
        mock.patch.object(runtime, "synchronize", autospec=True) as spy_sync,
    ):
        runtime.optimizer_step(opt, fake_tpu, barrier=False, compile_tpu=False)
        assert spy_compiled.call_count == 0
        assert spy_eager_step.call_count == 1
        assert spy_sync.call_count == 0

        runtime.optimizer_step(opt, fake_tpu, barrier=True)
        assert spy_compiled.call_count == 1
        assert spy_eager_step.call_count == 1
        assert spy_sync.call_count == 1
