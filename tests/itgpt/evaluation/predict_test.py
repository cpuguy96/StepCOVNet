"""Tests for ``stepcovnet.itgpt.evaluation.predict``."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.evaluation import predict, types


def _mini_chart(*, n_beats: int = 8) -> ddcl_datasets.DdclChart:
    """Create a tiny synthetic chart."""
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 120.0
    return ddcl_datasets.DdclChart(
        song_key="pack/song",
        difficulty="easy",
        meter=6,
        beat_audio=np.zeros(
            (
                n_beats,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS,
                constants.N_CHANNELS,
            ),
            dtype=np.float32,
        ),
        stream=stream,
        slots=slots,
        memlen=0,
    )


class _DummySlotHoldModel(nn.Module):
    """Minimal placement model exposing ``forward_with_hold_probs``."""

    difficulty_source = constants.DIFFICULTY_SOURCE_METER
    hold_event_head = True

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        audio = inputs["audio"]
        return torch.full(
            (int(audio.shape[0]), int(audio.shape[1]), constants.N_SLOTS),
            0.3,
            dtype=torch.float32,
            device=audio.device,
        )

    def forward_with_hold_probs(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs = self.forward(inputs)
        hs = torch.full_like(probs, 0.2)
        he = torch.full_like(probs, 0.1)
        return probs, hs, he


def test_public_all_exports_only() -> None:
    """``predict.__all__`` contains only public symbols."""
    assert predict.__all__
    assert all(not name.startswith("_") for name in predict.__all__)


def test_predict_chart_slots_and_holds_batching() -> None:
    """Test ``predict_chart_slots`` and ``predict_charts_slots_and_holds``."""
    model = _DummySlotHoldModel()
    c1 = _mini_chart(n_beats=6)
    c2 = _mini_chart(n_beats=10)

    single = predict.predict_chart_slots(model, c1, max_beats=16)
    assert single.shape == (6, constants.N_SLOTS)
    assert np.allclose(single, 0.3)

    onsets, hs, he = predict.predict_charts_slots_and_holds(
        model, [c1, c2], max_beats=16, batch_size=2, include_hold_probs=True
    )
    assert [arr.shape for arr in onsets] == [
        (6, constants.N_SLOTS),
        (10, constants.N_SLOTS),
    ]
    assert hs is not None and he is not None
    assert np.allclose(hs[0], 0.2)
    assert np.allclose(he[1], 0.1)


def test_self_cond_validation_and_wrapper_resolution() -> None:
    """Check argument validation and ``supports_draft_probs``."""
    assert predict.resolve_self_cond_args(2, 0.25, 0.5) == (2, 0.25, 0.5)
    with pytest.raises(ValueError, match="self_cond_passes"):
        predict.resolve_self_cond_args(0, 0.0, 1.0)
    assert predict.supports_draft_probs(lambda x, draft_probs=None: x)
    assert not predict.supports_draft_probs(lambda x: x)
    assert isinstance(
        predict.as_predictor(_DummySlotHoldModel()), types.TorchSlotPredictor
    )
