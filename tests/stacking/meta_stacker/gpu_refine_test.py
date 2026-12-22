from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.stacking.meta_stacker import gpu_refine, model
from stepcovnet.stage2 import constants


def test_ensure_gpu_meta_buffers_populates_cpu_tensors() -> None:
    m = model.CausalEnsembleMetaStacker(n_models=2, top_k=8, seq_dim=16)
    w_t, nk_oh, act_f, r_norm = gpu_refine.ensure_gpu_meta_buffers(
        m, torch.device("cpu"), weights=(0.5, 0.5)
    )
    assert w_t.shape == (2,)
    assert nk_oh.shape[0] == 256
    assert act_f.shape == (256,)
    assert r_norm.shape == (8,)


def test_gpu_refine_kind_cal_no_bb_no_fam_precomputed_and_validation() -> None:
    m = model.CausalEnsembleMetaStacker(
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("itgpt", "itgpt"),
        model_backbones=("mert", "mert"),
        use_kind_calibration_features=True,
        stage1_aux_mode="jump",
        weights=(0.5, 0.5),
        dropout=0.0,
    ).eval()
    gpu_refine.ensure_gpu_meta_buffers(m, torch.device("cpu"), weights=(0.5, 0.5))
    # Changing weights invalidates kind-cal CG cache cleanly.
    gpu_refine.ensure_gpu_meta_buffers(m, torch.device("cpu"), weights=(0.7, 0.3))

    with pytest.raises(ValueError, match="Expected step_logits_gpu shape"):
        gpu_refine.refine_step_logits_batched(
            m,
            torch.zeros((1, 1, constants.N_ARROW_CLASSES), dtype=torch.float32),
            holding=np.zeros((1, constants.N_PANELS), dtype=np.float32),
            is_last_step=np.array([False]),
            progress=np.array([0.0], dtype=np.float32),
            delta_beat_prev=np.array([0.5], dtype=np.float32),
            delta_beat_next=np.array([0.5], dtype=np.float32),
            diff_onehot=np.zeros(
                (1, len(constants.DIFFICULTY_LABELS)), dtype=np.float32
            ),
            use_cudagraph=False,
        )

    base_tail_dim = 3 + constants.N_PANELS + len(constants.DIFFICULTY_LABELS)
    out, _ = gpu_refine.refine_step_logits_batched(
        m,
        torch.zeros((1, 2, constants.N_ARROW_CLASSES), dtype=torch.float32),
        holding=np.zeros((1, constants.N_PANELS), dtype=np.float32),
        is_last_step=np.array([False]),
        progress=np.array([0.0], dtype=np.float32),
        delta_beat_prev=np.array([0.5], dtype=np.float32),
        delta_beat_next=np.array([0.5], dtype=np.float32),
        diff_onehot=np.zeros((1, len(constants.DIFFICULTY_LABELS)), dtype=np.float32),
        stage1_aux_probs=np.array([[0.2, 0.1, 0.0]], dtype=np.float32),
        use_cudagraph=False,
        precomputed_legal_np=np.ones((1, constants.N_ARROW_CLASSES), dtype=bool),
        precomputed_crossed_np=np.zeros(
            (1, constants.N_ARROW_CLASSES), dtype=np.float32
        ),
        precomputed_tail_np=np.zeros((1, base_tail_dim), dtype=np.float32),
    )
    assert out.shape == (1, constants.N_ARROW_CLASSES)
    assert torch.all(torch.isfinite(out))

    m_plain = model.CausalEnsembleMetaStacker(
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("itgpt", "itgpt"),
        weights=(0.5, 0.5),
        dropout=0.0,
    ).eval()
    out_plain, _ = gpu_refine.refine_step_logits_batched(
        m_plain,
        torch.zeros((1, 2, constants.N_ARROW_CLASSES), dtype=torch.float32),
        holding=np.zeros((1, constants.N_PANELS), dtype=np.float32),
        is_last_step=np.array([False]),
        progress=np.array([0.0], dtype=np.float32),
        delta_beat_prev=np.array([0.5], dtype=np.float32),
        delta_beat_next=np.array([0.5], dtype=np.float32),
        diff_onehot=np.zeros((1, len(constants.DIFFICULTY_LABELS)), dtype=np.float32),
        use_cudagraph=False,
    )
    assert out_plain.shape == (1, constants.N_ARROW_CLASSES)


def test_refine_step_logits_batched_cuda_cudagraph_dispatch() -> None:
    import types
    from unittest import mock

    m = model.CausalEnsembleMetaStacker(
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("itgpt", "itgpt"),
        weights=(0.5, 0.5),
        dropout=0.0,
    ).eval()
    expected_out = torch.zeros((1, constants.N_ARROW_CLASSES), dtype=torch.float32)
    expected_h = torch.zeros((1, 1, 8), dtype=torch.float32)
    fake_runner = types.SimpleNamespace(
        run_step=lambda *a, **kw: (expected_out, expected_h)
    )
    orig_device = torch.device
    orig_from_np = torch.from_numpy
    orig_arange_cg = torch.arange
    orig_tensor_cg = torch.tensor
    orig_zeros_cg = torch.zeros
    cuda_dev = orig_device("cuda")
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0, autospec=True),
        mock.patch.object(
            gpu_refine,
            "get_or_create_meta_cg_runner",
            return_value=fake_runner,
            autospec=True,
        ) as m_cg,
        mock.patch.object(
            torch.Tensor,
            "to",
            new=lambda self_t, *a, **kw: self_t,
        ),
        mock.patch.object(
            torch,
            "arange",
            side_effect=lambda *a, **kw: orig_arange_cg(
                *a, **{k: v for k, v in kw.items() if k != "device"}
            ),
            autospec=True,
        ),
        mock.patch.object(
            torch,
            "tensor",
            side_effect=lambda *a, **kw: orig_tensor_cg(
                *a, **{k: v for k, v in kw.items() if k != "device"}
            ),
            autospec=True,
        ),
        mock.patch.object(
            torch,
            "zeros",
            side_effect=lambda *a, **kw: orig_zeros_cg(
                *a, **{k: v for k, v in kw.items() if k != "device"}
            ),
            autospec=True,
        ),
        mock.patch.object(
            torch,
            "from_numpy",
            side_effect=lambda arr: orig_from_np(arr),
            autospec=True,
        ),
    ):
        # Use a step tensor tagged with cuda_dev via a thin wrapper.
        step_t = types.SimpleNamespace(
            ndim=3,
            shape=(1, 2, constants.N_ARROW_CLASSES),
            device=cuda_dev,
            dtype=torch.float32,
        )
        out_cg, h_cg = gpu_refine.refine_step_logits_batched(
            m,
            step_t,  # type: ignore[arg-type]
            holding=np.zeros((1, constants.N_PANELS), dtype=np.float32),
            is_last_step=np.array([False]),
            progress=np.array([0.0], dtype=np.float32),
            delta_beat_prev=np.array([0.5], dtype=np.float32),
            delta_beat_next=np.array([0.5], dtype=np.float32),
            diff_onehot=np.zeros(
                (1, len(constants.DIFFICULTY_LABELS)), dtype=np.float32
            ),
            use_cudagraph=True,
        )
    assert out_cg is expected_out
    assert h_cg is expected_h
    m_cg.assert_called_once()

    # Cover runner is None fallback to eager GPU path (544->553).
    orig_to_t = torch.Tensor.to
    orig_arange = torch.arange
    orig_tensor = torch.tensor
    orig_zeros = torch.zeros
    orig_from_np2 = torch.from_numpy
    step_cpu = torch.zeros((1, 2, constants.N_ARROW_CLASSES), dtype=torch.float32)

    class _CudaTagTensor:
        ndim = 3
        shape = step_cpu.shape
        device = cuda_dev
        dtype = step_cpu.dtype

        def float(self) -> torch.Tensor:
            return step_cpu

        def to(self, *a: object, **kw: object) -> torch.Tensor:
            return step_cpu

    def _cpu_kw(kw: dict[str, object]) -> dict[str, object]:
        dev = kw.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            return {**kw, "device": orig_device("cpu")}
        return kw

    def _remap_to(self_t: torch.Tensor, *a: object, **kw: object) -> torch.Tensor:
        new_a = tuple(
            orig_device("cpu")
            if isinstance(x, torch.device) and x.type == "cuda"
            else x
            for x in a
        )
        return orig_to_t(self_t, *new_a, **_cpu_kw(kw))  # type: ignore[arg-type]

    with (
        mock.patch.object(
            gpu_refine,
            "get_or_create_meta_cg_runner",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(torch.Tensor, "to", new=_remap_to),
        mock.patch.object(
            torch,
            "arange",
            new=lambda *a, **kw: orig_arange(*a, **_cpu_kw(kw)),  # type: ignore[arg-type]
        ),
        mock.patch.object(
            torch,
            "tensor",
            new=lambda *a, **kw: orig_tensor(*a, **_cpu_kw(kw)),  # type: ignore[arg-type]
        ),
        mock.patch.object(
            torch,
            "zeros",
            new=lambda *a, **kw: orig_zeros(*a, **_cpu_kw(kw)),  # type: ignore[arg-type]
        ),
        mock.patch.object(
            torch,
            "from_numpy",
            side_effect=lambda arr: orig_from_np2(arr),
            autospec=True,
        ),
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0, autospec=True),
    ):
        out_fb, _ = gpu_refine.refine_step_logits_batched(
            model.CausalEnsembleMetaStacker(
                n_models=2,
                top_k=4,
                seq_dim=8,
                model_families=("itgpt", "itgpt"),
                weights=(0.5, 0.5),
                dropout=0.0,
            ).eval(),
            _CudaTagTensor(),  # type: ignore[arg-type]
            holding=np.zeros((1, constants.N_PANELS), dtype=np.float32),
            is_last_step=np.array([False]),
            progress=np.array([0.0], dtype=np.float32),
            delta_beat_prev=np.array([0.5], dtype=np.float32),
            delta_beat_next=np.array([0.5], dtype=np.float32),
            diff_onehot=np.zeros(
                (1, len(constants.DIFFICULTY_LABELS)), dtype=np.float32
            ),
            use_cudagraph=True,
        )
    assert out_fb.shape == (1, constants.N_ARROW_CLASSES)
