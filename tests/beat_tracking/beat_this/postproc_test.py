from __future__ import annotations

import numpy as np
import torch
from torch import nn

from stepcovnet.beat_tracking.beat_this import postproc as beat_this_postproc


class _StubBeatModel(nn.Module):
    """Return synthetic framewise logits with peaks at frames 10 and 20."""

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b, t, _ = x.shape
        beat = torch.full((b, t), -2.0, dtype=x.dtype, device=x.device)
        db = torch.full((b, t), -2.0, dtype=x.dtype, device=x.device)
        if t > 20:
            beat[:, 10] = 3.0
            beat[:, 20] = 3.0
            db[:, 10] = 3.0
        return {"beat": beat, "downbeat": db}


def test_public_all_exports_only() -> None:
    """``beat_this_postproc.__all__`` exports strictly public symbols."""
    assert beat_this_postproc.__all__
    assert all(not s.startswith("_") for s in beat_this_postproc.__all__)
    for sym in beat_this_postproc.__all__:
        assert hasattr(beat_this_postproc, sym), sym


def test_spectrogram_split_predict_and_postprocess() -> None:
    """Exercise ``LogMelSpectrogram``, chunk aggregation, and peak refinement."""
    spect_fn = beat_this_postproc.LogMelSpectrogram()
    wav = torch.zeros(beat_this_postproc.BEAT_THIS_SR, dtype=torch.float32)
    spect = spect_fn(wav)
    assert spect.ndim == 2 and spect.shape[1] == 128

    beat_l, db_l = beat_this_postproc.split_predict_aggregate(
        torch.zeros((40, 128)), _StubBeatModel(), chunk_size=24, border_size=2
    )
    assert beat_l.shape == (40,) and db_l.shape == (40,)

    refined = beat_this_postproc.refine_peak_frames_parabolic(
        np.array([2.0], dtype=np.float64),
        np.array([0.0, 1.0, 3.0, 2.0, 0.0], dtype=np.float64),
    )
    assert refined[0] > 2.0

    beats, downbeats = beat_this_postproc.postprocess_minimal(
        beat_l, db_l, fps=50, sub_frame=True
    )
    assert beats.size >= 1 and downbeats.size >= 1


def test_split_predict_aggregate_batches_uniform_chunks() -> None:
    """Uniform multi-chunk spectrograms run in a single batched model forward call."""
    calls: list[tuple[int, ...]] = []

    class _CountingStubModel(_StubBeatModel):
        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            calls.append(tuple(x.shape))
            return super().forward(x)

    beat_l, db_l = beat_this_postproc.split_predict_aggregate(
        torch.zeros((60, 128)), _CountingStubModel(), chunk_size=24, border_size=2
    )
    assert beat_l.shape == (60,) and db_l.shape == (60,)
    assert len(calls) == 1
    assert calls[0][0] > 1


def test_aggregate_keep_last_and_parabolic_edge_cases() -> None:
    chunks = [
        {"beat": torch.full((6,), 1.0), "downbeat": torch.full((6,), 0.0)},
        {"beat": torch.full((6,), 2.0), "downbeat": torch.full((6,), 1.0)},
    ]
    starts = np.array([-1, 1], dtype=np.int64)
    beat_full, db_full = beat_this_postproc.aggregate_prediction(
        chunks,
        starts,
        full_size=6,
        chunk_size=6,
        border_size=1,
        overlap_mode="keep_last",
    )
    assert beat_full.shape == (6,) and db_full.shape == (6,)
    assert float(beat_full[3]) == 2.0

    # Boundary frames and flat (non-concave) triplets stay unrefined.
    logits = np.array([2.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    frames = np.array([0.0, 2.0, 4.0], dtype=np.float64)
    refined = beat_this_postproc.refine_peak_frames_parabolic(frames, logits)
    np.testing.assert_array_equal(refined, frames)

    # Downbeat peaks without any beat peaks still return unique downbeat times.
    no_beats = torch.full((20,), -2.0)
    only_db = torch.full((20,), -2.0)
    only_db[10] = 3.0
    beats, downbeats = beat_this_postproc.postprocess_minimal(no_beats, only_db, fps=50)
    assert beats.size == 0
    assert downbeats.size == 1
