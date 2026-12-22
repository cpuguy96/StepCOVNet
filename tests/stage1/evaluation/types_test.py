from __future__ import annotations

import numpy as np
import torch
from torch import nn

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants, evaluation
from stepcovnet.stage1.evaluation import types


def _mini_chart(*, n_beats: int = 4, meter: int = 8) -> ddcl_datasets.DdclChart:
    """Build a minimal synthetic ``DdclChart`` for unit tests."""
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 120.0
    return ddcl_datasets.DdclChart(
        song_key="pack/song",
        difficulty="easy",
        meter=meter,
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


class _DummyModel(nn.Module):
    """Minimal module returning constant slot probabilities."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(1, 1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        audio = inputs["audio"]
        return torch.full(
            (int(audio.shape[0]), int(audio.shape[1]), constants.N_SLOTS),
            0.25,
            dtype=torch.float32,
            device=audio.device,
        )


def test_public_all_exports_only() -> None:
    """Both package facade and ``types`` export public-only ``__all__``."""
    assert types.__all__
    assert all(not name.startswith("_") for name in types.__all__)
    assert evaluation.__all__
    assert all(not name.startswith("_") for name in evaluation.__all__)


def test_torch_slot_predictor_and_slice_helpers() -> None:
    """Exercise ``TorchSlotPredictor``, ``AudioGroundingReport``, and slice helpers."""
    model = _DummyModel()
    model.train()
    predictor = types.TorchSlotPredictor(model)
    predictor_cpu = types.TorchSlotPredictor(model, device=torch.device("cpu"))
    assert predictor_cpu.device.type == "cpu"
    out = predictor.predict(
        {
            "audio": np.zeros((1, 4, 2), dtype=np.float32),
            "bpm": np.full((1, 4), 120.0, dtype=np.float32),
        }
    )
    assert out.shape == (1, 4, constants.N_SLOTS)
    assert np.allclose(out, 0.25)
    assert model.training

    assert types.meter_bucket(6) == "<=8"
    assert types.meter_bucket(10) == "9-10"
    assert types.meter_bucket(12) == "11-12"
    assert types.meter_bucket(15) == "13+"

    subdivs = types.subdivision_slot_map()
    assert sum(len(cols) for cols in subdivs.values()) == constants.N_SLOTS

    bucket: dict[str, list[int]] = {}
    types.add_counts(bucket, "quarter", types.Slot48Counts(2, 1, 1))
    finalized = types.finalize_slice_metrics(bucket, ("quarter", "8th"))
    assert list(finalized.keys()) == ["quarter"]
    assert abs(float(finalized["quarter"]["f1"]) - (4.0 / 6.0)) < 1e-6  # type: ignore[arg-type]

    cond = types.AudioGroundingConditionReport(
        corruption="none",
        slot_f1_at_05=0.8,
        slot_f1_max=0.85,
        slot_best_threshold=0.5,
        slot_null_f1_at_05=0.1,
        slot_skill_f1_at_05=0.7,
        slot_tp=8,
        slot_fp=2,
        slot_fn=2,
        micro_event_f1=0.75,
        micro_timing_match=0.7,
        n_pred=10,
        n_ref=10,
        mean_abs_prob_delta=0.0,
        slot_flip_rate=0.0,
        occupied_jaccard_distance=0.0,
    )
    rep = types.AudioGroundingReport(
        threshold=0.5,
        tolerance_sec=0.02,
        n_charts=1,
        n_beats=4,
        conditions={"none": cond},
        slot_f1_drop_shuffle=0.3,
        slot_f1_drop_zeros=0.4,
        event_f1_drop_shuffle=0.2,
        event_f1_drop_zeros=0.3,
    )
    assert rep.as_dict()["metric"] == "audio_grounding_ablation"

    types.validate_eval_charts([_mini_chart()], max_beats=8)

    import pytest

    with pytest.raises(TypeError, match="Expected dict"):
        predictor.predict("not-a-dict")
