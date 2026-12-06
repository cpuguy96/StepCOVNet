"""Tests for ``stepcovnet.itgpt.evaluation.slot48``."""

from __future__ import annotations

import pathlib

import numpy as np
import torch
from torch import nn

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.evaluation import slot48


def _chart_with_holds(*, n_beats: int = 8) -> ddcl_datasets.DdclChart:
    """Create a chart carrying both step slots and hold start/end slots."""
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    hs = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    he = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    hs[0, 0] = 1.0
    he[2, 0] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 130.0
    return ddcl_datasets.DdclChart(
        song_key="pack/hold_song",
        difficulty="medium",
        meter=8,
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
        hold_start_slots=hs,
        hold_end_slots=he,
    )


class _ConstHoldModel(nn.Module):
    """Module predicting positive probabilities at ``[0, 0]`` and ``[2, 0]``."""

    hold_event_head = True

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.tensor(0.0))

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        probs, _, _ = self.forward_with_hold_probs(inputs)
        return probs

    def forward_with_hold_probs(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_beats = int(inputs["audio"].shape[0]), int(inputs["audio"].shape[1])
        onset = torch.zeros((bsz, n_beats, constants.N_SLOTS), dtype=torch.float32)
        hs = torch.zeros_like(onset)
        he = torch.zeros_like(onset)
        onset[:, 0, 0] = 0.9
        hs[:, 0, 0] = 0.9
        he[:, 2, 0] = 0.9
        return onset, hs, he


def test_public_all_exports_only() -> None:
    """``slot48.__all__`` contains only public symbols."""
    assert slot48.__all__
    assert all(not name.startswith("_") for name in slot48.__all__)


def test_evaluate_slot48_and_holds_and_npz_roundtrip(tmp_path: pathlib.Path) -> None:
    """Verify ``evaluate_slot48_and_holds``, ``report_as_dict``, and ``save_val_probs_npz``."""
    charts = [_chart_with_holds()]
    model = _ConstHoldModel()

    rep, hold_metrics = slot48.evaluate_slot48_and_holds(model, charts, max_beats=16)
    assert rep.f1_at_05 == 1.0
    assert hold_metrics["hold_start_f1"] == 1.0
    assert hold_metrics["hold_end_f1"] == 1.0

    rep_dict = slot48.report_as_dict(rep, weights="eval")
    assert rep_dict["weights"] == "eval"

    hs_only = slot48.evaluate_hold_event_slots(model, charts, max_beats=16)
    assert hs_only["hold_start_f1"] == 1.0

    out_npz = slot48.save_val_probs_npz(
        tmp_path / "preds.npz",
        charts,
        [np.full((8, constants.N_SLOTS), 0.1, dtype=np.float32)],
    )
    loaded = np.load(out_npz, allow_pickle=False)
    assert loaded["onset_probs"].shape == (8, constants.N_SLOTS)
    assert loaded["song_keys"].tolist() == ["pack/hold_song"]
