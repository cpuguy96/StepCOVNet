from __future__ import annotations

from unittest import mock

import pytest
import torch

from stepcovnet.stage1 import config
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.families import common
from stepcovnet.stage1.trainers import eval_hooks, model_builder


def test_drop_path_uses_non_persistent_keep_prob_buffer_and_preserves_state_dict() -> (
    None
):
    """DropPath keeps state_dict empty and matches reference stochastic depth math."""
    dp_zero = common.DropPath(0.0)
    dp_a = common.DropPath(0.10)
    dp_b = common.DropPath(0.14)

    assert dp_zero.state_dict() == {}
    assert dp_a.state_dict() == {}
    assert dict(dp_a.named_buffers())["_keep_prob"].item() == pytest.approx(0.90)
    assert dict(dp_b.named_buffers())["_keep_prob"].item() == pytest.approx(0.86)

    x = torch.randn(4, 8, 16)
    dp_a.eval()
    torch.testing.assert_close(dp_a(x), x)

    dp_a.train()
    torch.manual_seed(1234)
    out = dp_a(x)

    torch.manual_seed(1234)
    keep_prob = 1.0 - 0.10
    expected_mask = (torch.rand((4, 1, 1), dtype=torch.float32) < keep_prob).to(
        x.dtype
    ) / keep_prob
    torch.testing.assert_close(out, x * expected_mask)


def test_drop_path_nonzero_rates_share_compiled_graph_without_recompile() -> None:
    """Distinct nonzero DropPath probabilities share one compiled Dynamo graph."""
    dp_a = common.DropPath(0.05)
    dp_b = common.DropPath(0.14)
    dp_a.train()
    dp_b.train()

    recompiles: list[int] = []

    def fn(mod: common.DropPath, x: torch.Tensor) -> torch.Tensor:
        return mod(x)

    try:
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="eager")
        with (
            mock.patch.object(
                torch, "rand", return_value=torch.full((4, 1, 1), 0.5), autospec=True
            ),
            torch.no_grad(),
        ):
            x = torch.ones(4, 10, 8)
            out_a = compiled(dp_a, x)
            before_count = torch._dynamo.utils.counters["frames"]["total"]
            out_b = compiled(dp_b, x)
            after_count = torch._dynamo.utils.counters["frames"]["total"]
            recompiles.append(after_count - before_count)

        torch.testing.assert_close(out_a, x / 0.95, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_b, x / 0.86, atol=1e-5, rtol=1e-5)
        assert recompiles == [0]
    finally:
        torch._dynamo.reset()


def test_log_epoch_diagnostics_defers_compiled_cuda_warnings_to_ep3(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Emit [perf-steady] on Ep 2 & 3 while deferring compiled CUDA warnings to Ep 3."""
    warned: set[str] = set()
    cuda_dev = torch.device("cuda", 0)

    eval_hooks.log_epoch_diagnostics(
        epoch_num=2,
        total_epochs=5,
        mean_train_loss=0.25,
        mean_val_loss=0.20,
        slot_f1_log_str=" val_slot_f1=0.7200",
        current_lr=2e-4,
        elapsed=215.0,
        data_s=1.0,
        gpu_s=185.0,
        val_s=29.0,
        steps_per_epoch=70,
        batch_size=4,
        target_device=cuda_dev,
        amp_dtype=torch.bfloat16,
        is_compiled=True,
        peak_gpu_util_pct=88.0,
        peak_mem_util_pct=65.0,
        warned_flags=warned,
    )
    ep2_out = capsys.readouterr().out
    assert "[perf-steady] ep=2 " in ep2_out
    assert "[PERF WARNING]" not in ep2_out

    eval_hooks.log_epoch_diagnostics(
        epoch_num=3,
        total_epochs=5,
        mean_train_loss=0.18,
        mean_val_loss=0.16,
        slot_f1_log_str="",
        current_lr=1.8e-4,
        elapsed=62.0,
        data_s=0.5,
        gpu_s=58.0,
        val_s=3.5,
        steps_per_epoch=70,
        batch_size=4,
        target_device=cuda_dev,
        amp_dtype=torch.bfloat16,
        is_compiled=True,
        peak_gpu_util_pct=99.0,
        peak_mem_util_pct=70.0,
        warned_flags=warned,
    )
    ep3_out = capsys.readouterr().out
    assert "[perf-steady] ep=3 " in ep3_out
    assert "[PERF WARNING]" not in ep3_out

    eval_hooks.log_epoch_diagnostics(
        epoch_num=3,
        total_epochs=5,
        mean_train_loss=0.18,
        mean_val_loss=0.16,
        slot_f1_log_str="",
        current_lr=1.8e-4,
        elapsed=72.0,
        data_s=0.5,
        gpu_s=68.0,
        val_s=3.5,
        steps_per_epoch=70,
        batch_size=4,
        target_device=cuda_dev,
        amp_dtype=torch.bfloat16,
        is_compiled=True,
        peak_gpu_util_pct=99.0,
        peak_mem_util_pct=70.0,
        warned_flags=warned,
    )
    ep3_slow_out = capsys.readouterr().out
    assert "[PERF WARNING] epoch 3: CUDA steady-state GPU time 68.0s > 60.0s" in (
        ep3_slow_out
    )


def test_bidelta_conv_ffn_compiles_with_zero_recompiles_across_lengths() -> None:
    """BiDelta conv/ffn submodules compile with dynamic=None and match eager math."""
    torch.manual_seed(17)
    block = arch_families.AdaLNZeroBiDeltaBlock(
        d_model=64, n_heads=4, cond_dim=64, chunk_size=16, dropout=0.0
    )
    block.eval()

    x1 = torch.randn(2, 40, 64, requires_grad=True)
    cond1 = torch.randn(2, 64)
    vm1 = torch.ones(2, 40, dtype=torch.bool)
    am1 = torch.zeros(2, 1, 40, 40)

    x2 = torch.randn(2, 72, 64, requires_grad=True)
    cond2 = torch.randn(2, 64)
    vm2 = torch.ones(2, 72, dtype=torch.bool)
    am2 = torch.zeros(2, 1, 72, 72)

    ref1 = block(x1.detach(), cond1, valid_mask=vm1, attn_mask=am1)
    ref2 = block(x2.detach(), cond2, valid_mask=vm2, attn_mask=am2)

    try:
        torch._dynamo.reset()
        block.conv.compile(backend="eager", dynamic=None)
        block.ffn.compile(backend="eager", dynamic=None)
        out1 = block(x1, cond1, valid_mask=vm1, attn_mask=am1)
        out1.sum().backward()
        out2 = block(x2, cond2, valid_mask=vm2, attn_mask=am2)
        out2.sum().backward()

        torch.testing.assert_close(out1.detach(), ref1, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out2.detach(), ref2, atol=1e-4, rtol=1e-4)
        assert x1.grad is not None and torch.isfinite(x1.grad).all()
        assert x2.grad is not None and torch.isfinite(x2.grad).all()
    finally:
        torch._dynamo.reset()


def test_compile_placement_blocks_compiles_bidelta_and_axial2d_inter_beat() -> None:
    """compile_placement_blocks compiles BiDelta conv/ffn inside UNet-DeltaNet and Axial2D."""
    for arch in ("unet_deltanet", "stage1_axial_2d"):
        exp_cfg = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="data/dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=48,
                difficulty_source="density",
            ),
            model=config.ItgptModelConfig(
                model_arch=arch,
                d_model=64,
                n_heads=4,
                n_enc_layers=2,
            ),
            run=config.ItgptRunConfig(epoch=1),
        )
        model = model_builder.build_model(exp_cfg, feature_dim=32)
        with mock.patch("torch.nn.Module.compile", autospec=True) as mock_compile:
            model_builder.compile_placement_blocks(model)
            assert mock_compile.call_count > 0
            for call in mock_compile.call_args_list:
                assert call.kwargs.get("dynamic") is None


def test_compile_placement_blocks_covers_transient_hold_event_and_bidelta_prep_finish() -> (
    None
):
    """compile_placement_blocks compiles transient_stem, hold_event, and BiDelta prep/finish."""
    exp_cfg = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="data/dummy.json",
            audio_feature_type="mert",
            n_frames_per_beat=48,
            difficulty_source="density",
        ),
        model=config.ItgptModelConfig(
            model_arch="unet_deltanet",
            d_model=64,
            n_heads=4,
            n_enc_layers=2,
            conformer_interval=2,
            gla_chunk_size=16,
            use_transient_stream=True,
            transient_dim=56,
            hold_event_head=True,
            hold_event_temporal_conv=True,
            hold_active_head=True,
            use_hierarchical_cascade=True,
            use_global_song_style=True,
        ),
        run=config.ItgptRunConfig(epoch=1),
    )
    model = model_builder.build_model(exp_cfg, feature_dim=32)
    compiled_fns: list[tuple[object, object]] = []

    def _spy_torch_compile(fn: object, *args: object, **kwargs: object) -> object:
        del args
        compiled_fns.append((fn, kwargs.get("dynamic")))
        return fn

    with (
        mock.patch("torch.nn.Module.compile", autospec=True),
        mock.patch("torch.compile", side_effect=_spy_torch_compile, autospec=True),
    ):
        model_builder.compile_placement_blocks(model)

    assert model.transient_stem is not None
    assert model.transient_stem._compiled_encode_slot48 is not None
    assert model.transient_stem._compiled_slot48_logit_delta is not None
    assert model.hold_event is not None
    assert model.hold_event._compiled_forward_full is not None
    assert model.cascade_head is not None
    assert model.cascade_head._compiled_forward is not None
    assert model.global_style_refiner is not None
    assert model.global_style_refiner._compiled_forward is not None
    blk0 = model.blocks[0]
    assert isinstance(blk0, arch_families.AdaLNZeroBiDeltaBlock)
    assert blk0.delta_fwd._compiled_prep is not None
    assert blk0.delta_fwd._compiled_finish_output is not None
    # WY scan must stay eager so SM 7.5 Dh > 32 / bf16 fallback (while Dh <= 32 fp16
    # can use fla-core) avoids Kogge-Stone recompile storms.
    assert blk0.delta_fwd._compiled_scan is None
    assert blk0.delta_bwd._compiled_prep is not None
    assert blk0.delta_bwd._compiled_finish_output is not None
    assert blk0.delta_bwd._compiled_scan is None
    assert all(dyn is None for _, dyn in compiled_fns)
    n_compiled_first = len(compiled_fns)
    with (
        mock.patch("torch.nn.Module.compile", autospec=True),
        mock.patch("torch.compile", side_effect=_spy_torch_compile, autospec=True),
    ):
        model_builder.compile_placement_blocks(model)
    assert len(compiled_fns) == n_compiled_first


def test_shared_prefix_recognizes_sliced_transient_and_beat_activation_views() -> None:
    """Charts slicing the same song's transient/activation arrays share one audio prefix."""
    import numpy as np

    from stepcovnet.slot48 import datasets as ddcl_datasets
    from stepcovnet.stage1.evaluation import shared_prefix

    n_beats = 16
    shared_audio = np.ones((n_beats + 2, 4, 8), dtype=np.float16)
    shared_tr = np.ones((n_beats + 2, 4, 6), dtype=np.float16)
    shared_act = np.ones((n_beats + 2, 4, 2), dtype=np.float16)

    def _mk(meter: int) -> ddcl_datasets.DdclChart:
        return ddcl_datasets.DdclChart(
            song_key="pack/song_a",
            difficulty=f"d{meter}",
            meter=meter,
            beat_audio=shared_audio[:n_beats],
            stream=np.zeros((n_beats, 2), dtype=np.float32),
            slots=np.zeros((n_beats, 48), dtype=np.float32),
            memlen=16,
            gt_times_sec=np.zeros(0, dtype=np.float64),
            beat_activations=shared_act[:n_beats],
            transient_features=shared_tr[:n_beats],
        )

    c0, c1, c2 = _mk(3), _mk(6), _mk(9)
    assert c0.transient_features is not c1.transient_features
    assert c0.beat_activations is not c1.beat_activations
    assert shared_prefix._charts_share_audio_inputs([c0, c1, c2])
    assert shared_prefix.array_buffer_identity(
        c0.transient_features
    ) == shared_prefix.array_buffer_identity(c1.transient_features)
    assert shared_prefix.array_buffer_identity(
        c0.beat_activations
    ) == shared_prefix.array_buffer_identity(c1.beat_activations)


def test_vectorized_binary_auroc_matches_tie_aware_reference() -> None:
    """Vectorized _binary_auroc matches exact Mann-Whitney U midrank formula under ties."""
    import numpy as np

    from stepcovnet.stage1.evaluation import slot48

    rng = np.random.default_rng(7)
    scores = rng.choice(
        np.array([0.0, 0.1, 0.25, 0.5, 0.75, 1.0], dtype=np.float32), 2000
    )
    labels = rng.random(2000) < 0.12

    # Naive O(N) tie-aware midrank reference
    y = labels.astype(np.bool_)
    s = scores.astype(np.float64)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    diff_idx = np.flatnonzero(np.diff(s_sorted) != 0) + 1
    for lo, hi in zip(
        np.concatenate(([0], diff_idx)),
        np.concatenate((diff_idx, [s.size])),
        strict=True,
    ):
        ranks[lo:hi] = 0.5 * float(lo + hi + 1)
    n_pos = int(np.count_nonzero(y))
    n_neg = int(y.size - n_pos)
    ref = float((np.sum(ranks[y[order]]) - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))

    got = slot48._binary_auroc(scores, labels)
    assert got == pytest.approx(ref, abs=1e-12)
    assert np.isnan(slot48._binary_auroc(scores, np.zeros_like(labels)))
    assert np.isnan(slot48._binary_auroc(scores, np.ones_like(labels)))


def test_fused_audio_context_and_novelty_parity_and_unet_enc6_dec6_compile() -> None:
    """Single-pass audio_context+novelty matches separate calls and compiles enc6/dec6."""
    from stepcovnet.stage1 import audio_context

    torch.manual_seed(11)
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        aud = torch.randn(2, 24, 12, 64, dtype=dt)
        aud[:, 4:6] = aud[:, 4:5]
        aud[:, -4:] = 0.0
        bm = torch.ones(2, 24, dtype=torch.float32)
        bm[:, -4:] = 0.0
        b_ref, s_ref = audio_context.extract_audio_context(aud, bm)
        n_ref = audio_context.extract_acoustic_novelty(aud, bm)
        b_got, s_got, n_got = audio_context.extract_audio_context_and_novelty(aud, bm)
        torch.testing.assert_close(b_got, b_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s_got, s_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(n_got, n_ref, atol=1e-5, rtol=1e-5)

    exp_cfg = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="data/dummy.json",
            audio_feature_type="mert",
            n_frames_per_beat=48,
            difficulty_source="density",
        ),
        model=config.ItgptModelConfig(
            model_arch="unet_deltanet",
            d_model=64,
            n_heads=4,
            n_enc_layers=2,
            conformer_interval=2,
            gla_chunk_size=16,
            use_audio_context=True,
            use_acoustic_novelty=True,
        ),
        run=config.ItgptRunConfig(epoch=1),
    )
    model = model_builder.build_model(exp_cfg, feature_dim=32)
    compiled_mods: list[object] = []

    def _spy_mod_compile(self: object, *args: object, **kwargs: object) -> None:
        del args, kwargs
        compiled_mods.append(self)

    with (
        mock.patch("torch.nn.Module.compile", new=_spy_mod_compile),
        mock.patch("torch.compile", side_effect=lambda fn, **kw: fn, autospec=True),
    ):
        model_builder.compile_placement_blocks(model)

    assert model.dec6_block in compiled_mods
    for blk in model.enc6_blocks:
        assert blk in compiled_mods
    assert model._compiled_extract_audio_context_and_novelty is not None
