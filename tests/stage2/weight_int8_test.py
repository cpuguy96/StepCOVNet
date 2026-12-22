from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.stage1.models.baselines import transformer as itgpt_tx
from stepcovnet.stage2 import config, constants, datasets, models, weight_int8
from stepcovnet.stage2.evaluation import ensemble_generate
from stepcovnet.stage2.models.families import gla as gla_model


def _toy_chart(n_steps: int = 8) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="pack/w8_song",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 1.6, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 3.2, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def test_public_all_exports_only() -> None:
    """``weight_int8.__all__`` exports public symbols only."""
    assert weight_int8.__all__
    assert all(not s.startswith("_") for s in weight_int8.__all__)
    for sym in weight_int8.__all__:
        assert hasattr(weight_int8, sym), sym


def test_int8_weight_linear_quant_dequant_parity_and_dtypes() -> None:
    """Verify ``torch._weight_int8pack_mm`` matches quant-dequant and small-weight FP."""
    torch.manual_seed(7)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        lin = torch.nn.Linear(64, 128, bias=True).to(dt).eval()
        with torch.no_grad():
            lin.weight.normal_(std=0.02)
            lin.bias.normal_(std=0.01)
        x = torch.randn(3, 5, 64, dtype=dt)
        w_int8, scales = weight_int8.quantize_per_channel_int8(lin.weight)
        out_q = weight_int8.int8_weight_linear(x, w_int8, scales, lin.bias)
        assert out_q.shape == (3, 5, 128)
        assert out_q.dtype == dt

        w_deq = (w_int8.to(torch.float32) * scales.to(torch.float32).unsqueeze(1)).to(
            dt
        )
        out_deq = torch.nn.functional.linear(x, w_deq, lin.bias)
        deq_diff = float((out_q.float() - out_deq.float()).abs().max().item())
        assert deq_diff < (2e-2 if dt == torch.bfloat16 else 5e-3)

        out_fp = lin(x)
        fp_diff = float((out_q.float() - out_fp.float()).abs().max().item())
        assert fp_diff < 1e-2


def test_k4_equivariant_linear_weight_int8_eval_and_train_guard() -> None:
    """Verify K4EquivariantLinear INT8 parity, equivariance, and train() cache clear."""
    torch.manual_seed(13)
    lin = gla_model.K4EquivariantLinear(16, 32, bias=True).eval()
    with torch.no_grad():
        lin.weight.normal_(std=0.02)
        assert lin.bias is not None
        lin.bias.normal_(std=0.01)
    x = torch.randn(2, 4, 4, 16)
    with torch.no_grad():
        y_fp = lin(x)
        lin.set_weight_int8(True)
        assert lin._eval_int8_val is not None
        y_q = lin(x)
    assert float((y_q - y_fp).abs().max().item()) < 1e-2

    # K4 equivariance preserved under group permutation.
    perm = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    with torch.no_grad():
        for g in (1, 2, 3):
            g_perm = perm ^ g
            y_perm = lin(x[..., g_perm, :])
            torch.testing.assert_close(
                y_perm, y_q[..., g_perm, :], atol=1e-4, rtol=1e-4
            )

    # Switching back to train() clears int8 cache and allows gradients.
    lin.train(True)
    assert lin._eval_int8_val is None
    y_tr = lin(x)
    y_tr.sum().backward()
    assert lin.weight.grad is not None

    lin.eval()
    lin.set_weight_int8(False)
    with torch.no_grad():
        torch.testing.assert_close(lin(x), y_fp, atol=1e-6, rtol=1e-6)


def test_pack_ffn_and_k4_ensemble_greedy_parity() -> None:
    """Verify opt-in INT8 packing on Transformer FFN and K4-ITGPT greedy parity."""
    torch.manual_seed(19)
    ffn = itgpt_tx.ItgptFFN(32, dropout=0.0).eval()
    with torch.no_grad():
        for p in ffn.parameters():
            p.normal_(std=0.02)
    x_ffn = torch.randn(2, 6, 32)
    with torch.no_grad():
        y_ffn_fp = ffn(x_ffn)
    n_packed = weight_int8.pack_selection_weight_int8(
        ffn, enabled=True, min_numel=0, keep_fp_weight=True
    )
    assert n_packed == 2
    assert isinstance(ffn.dense1, weight_int8.WeightInt8Linear)
    with torch.no_grad():
        y_ffn_q = ffn(x_ffn)
    assert float((y_ffn_q - y_ffn_fp).abs().max().item()) < 1e-2
    n_unpacked = weight_int8.pack_selection_weight_int8(ffn, enabled=False, min_numel=0)
    assert n_unpacked == 2
    assert isinstance(ffn.dense1, torch.nn.Linear)

    # Released FP weight raises in training/grad mode.
    weight_int8.pack_selection_weight_int8(
        ffn, enabled=True, min_numel=0, keep_fp_weight=False
    )
    ffn.train(True)
    with pytest.raises(RuntimeError, match="FP weights were released"):
        _ = ffn(x_ffn)

    # End-to-end synthetic K4-ITGPT ensemble greedy parity with weight_int8=True.
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=8,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=64,
            n_heads=4,
            n_audio_layers=0,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
        ),
        run=config.SelectionRunConfig(),
    )
    m1 = models.build_selection_model(exp).eval()
    m2 = models.build_selection_model(exp).eval()
    with torch.no_grad():
        for mdl in (m1, m2):
            for p in mdl.parameters():
                if p.ndim >= 2:
                    p.normal_(std=0.02)
    ch = _toy_chart(8)
    codes_fp = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
        [(m1, exp), (m2, exp)],
        [[ch, ch]],
        [0.5, 0.5],
        device=torch.device("cpu"),
        greedy=True,
        compile_step=False,
        weight_int8=False,
    )
    codes_q = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
        [(m1, exp), (m2, exp)],
        [[ch, ch]],
        [0.5, 0.5],
        device=torch.device("cpu"),
        greedy=True,
        compile_step=False,
        weight_int8=True,
    )
    np.testing.assert_array_equal(codes_q[0], codes_fp[0])
    # Context scope must restore original FP layers after call.
    assert not any(
        isinstance(mod, weight_int8.WeightInt8Linear)
        or bool(getattr(mod, "use_weight_int8", False))
        for mod in m1.modules()
    )


def test_weight_int8_edge_cases_and_scope_restore() -> None:
    with pytest.raises(ValueError, match="Expected 2D weight tensor"):
        weight_int8.quantize_per_channel_int8(torch.zeros(8))

    w_int8, scales = weight_int8.quantize_per_channel_int8(torch.randn(16, 8))
    empty_out = weight_int8.int8_weight_linear(torch.zeros(0, 8), w_int8, scales)
    assert empty_out.shape == (0, 16)

    for use_bias in (True, False):
        lin = torch.nn.Linear(8, 16, bias=use_bias).eval()
        wrapped = weight_int8.WeightInt8Linear(lin, keep_fp_weight=False).eval()
        with torch.no_grad():
            y = wrapped(torch.randn(2, 8))
        assert y.shape == (2, 16)
        restored = wrapped.unwrap()
        assert isinstance(restored, torch.nn.Linear)
        assert (restored.bias is not None) == use_bias

    # K4EquivariantLinear already enabled before entering scope stays enabled on exit.
    k4 = gla_model.K4EquivariantLinear(8, 16, bias=False).eval()
    assert weight_int8.pack_selection_weight_int8(k4, enabled=False) == 0
    assert (
        weight_int8.pack_selection_weight_int8(k4, enabled=True, min_numel=10**9) == 0
    )
    k4.set_weight_int8(True)
    with weight_int8.selection_weight_int8_scope([k4], enabled=True, min_numel=0):
        assert k4.use_weight_int8 is True
    assert k4.use_weight_int8 is True
    k4.set_weight_int8(False)
