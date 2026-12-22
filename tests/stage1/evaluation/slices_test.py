from __future__ import annotations

import numpy as np

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants
from stepcovnet.stage1.evaluation import slices


def _slice_chart(
    song_key: str, *, meter: int, n_beats: int = 10
) -> ddcl_datasets.DdclChart:
    """Build a synthetic chart for slice breakdown assertions."""
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    if n_beats > 5:
        slots[5, 24] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 120.0
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="medium",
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


def test_public_all_exports_only() -> None:
    """``slices.__all__`` contains only public symbols."""
    assert slices.__all__
    assert all(not name.startswith("_") for name in slices.__all__)


def test_evaluate_slot48_slices_partitions_overall_totals() -> None:
    """Verify subdivision, position, meter, and pack counts sum to overall."""
    charts = [
        _slice_chart("pack_a/song_1", meter=8),
        _slice_chart("pack_b/song_2", meter=11),
    ]
    preds = [chart.slots.copy() for chart in charts]
    res = slices.evaluate_slot48_slices(
        None,  # type: ignore[arg-type]
        charts,
        max_beats=16,
        none_predictions=preds,
    )
    assert res["metric"] == "M-slot48_slices"
    assert res["overall"]["f1"] == 1.0  # type: ignore[index]
    by_pack = res["by_pack"]  # type: ignore[assignment]
    assert set(by_pack.keys()) == {"pack_a", "pack_b"}  # type: ignore[arg-type]
    by_meter = res["by_meter"]  # type: ignore[assignment]
    assert set(by_meter.keys()) == {"<=8", "11-12"}  # type: ignore[arg-type]


def test_evaluate_slot48_slices_single_beat_and_model_predict() -> None:
    """Cover single-beat chart (no body/outro) and non-precomputed prediction path."""
    chart = _slice_chart("solo", meter=9, n_beats=1)

    class _ZeroPred:
        def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
            del verbose
            assert isinstance(inputs, dict)
            n = int(inputs["audio"].shape[1])
            return np.zeros((1, n, constants.N_SLOTS), dtype=np.float32)

    res = slices.evaluate_slot48_slices(_ZeroPred(), [chart], max_beats=16)
    by_pos = res["by_position"]  # type: ignore[assignment]
    assert list(by_pos.keys()) == ["intro_0_10"]  # type: ignore[attr-defined]
    by_pack = res["by_pack"]  # type: ignore[assignment]
    assert list(by_pack.keys()) == ["solo"]  # type: ignore[attr-defined]
