from __future__ import annotations

import pathlib

import numpy as np
import torch
from torch import nn

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants
from stepcovnet.stage1.evaluation import slot48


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

    rep_pre = slot48.evaluate_slot48(
        model,
        charts,
        max_beats=16,
        none_predictions=[charts[0].slots.copy()],
    )
    assert rep_pre.f1_at_05 == 1.0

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


def test_slot48_hold_dur_jump_and_validation_branches(tmp_path: pathlib.Path) -> None:
    """Cover AUROC single-class, hold_dur/jump metrics, empty/no-hold, and NPZ errors."""
    import dataclasses
    import math

    import pytest

    base = _chart_with_holds()
    hd_slots = np.full((8, constants.N_SLOTS), -100, dtype=np.int64)
    hd_slots[0, 0] = 0
    jmp_slots = np.zeros((8, constants.N_SLOTS), dtype=np.float32)
    jmp_slots[1, 0] = 1.0
    chart = dataclasses.replace(base, hold_dur_slots=hd_slots, jump_slots=jmp_slots)
    hs_pred = np.zeros((8, constants.N_SLOTS), dtype=np.float32)
    he_pred = np.zeros((8, constants.N_SLOTS), dtype=np.float32)
    hd_logits = np.zeros((8, constants.N_SLOTS, 8), dtype=np.float32)
    hd_logits[0, 0, 0] = 5.0
    jmp_pred = np.zeros((8, constants.N_SLOTS), dtype=np.float32)
    jmp_pred[1, 0] = 0.9

    m = slot48.score_hold_event_predictions(
        [hs_pred],
        [he_pred],
        [chart],
        hold_dur_preds=[hd_logits],
        jump_preds=[jmp_pred],
    )
    assert m["hold_dur_top1_acc"] == 1.0
    assert "hold_dur_mae_beats" in m
    assert m["jump_f1"] == 1.0
    assert m["hold_start_auroc"] == 0.5

    # single-class AUROC returns NaN
    no_hs_chart = dataclasses.replace(
        base, hold_start_slots=np.zeros_like(base.hold_start_slots)
    )
    m_single = slot48.score_hold_event_predictions([hs_pred], [he_pred], [no_hs_chart])
    assert math.isnan(m_single["hold_start_auroc"])

    # hold_dur_preds with all -100 targets skips acc/mae
    m_empty_hd = slot48.score_hold_event_predictions(
        [hs_pred],
        [he_pred],
        [base],
        hold_dur_preds=[hd_logits],
    )
    assert "hold_dur_top1_acc" not in m_empty_hd

    # evaluate_hold_event_slots: empty charts and model without hold head
    assert slot48.evaluate_hold_event_slots(_ConstHoldModel(), []) == {}

    class _NoHold(nn.Module):
        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            audio = inputs["audio"]
            return torch.zeros(
                (int(audio.shape[0]), int(audio.shape[1]), constants.N_SLOTS)
            )

    assert slot48.evaluate_hold_event_slots(_NoHold(), [base], max_beats=16) == {}

    # save_val_probs_npz optional arrays and mismatch errors
    out_npz = slot48.save_val_probs_npz(
        tmp_path / "full.npz",
        [base],
        [hs_pred],
        hold_start_probs=[hs_pred],
        hold_end_probs=[he_pred],
        beat_transition_probs=[np.zeros((8,), dtype=np.float32)],
        jump_probs=[jmp_pred],
    )
    with np.load(out_npz, allow_pickle=False) as loaded:
        assert "beat_transition_probs" in loaded
        assert "jump_probs" in loaded

    with pytest.raises(ValueError, match="hold_start_probs"):
        slot48.save_val_probs_npz(
            tmp_path / "e.npz", [base], [hs_pred], hold_start_probs=[]
        )
    with pytest.raises(ValueError, match="hold_end_probs"):
        slot48.save_val_probs_npz(
            tmp_path / "e.npz", [base], [hs_pred], hold_end_probs=[]
        )
    with pytest.raises(ValueError, match="beat_transition_probs"):
        slot48.save_val_probs_npz(
            tmp_path / "e.npz", [base], [hs_pred], beat_transition_probs=[]
        )
    with pytest.raises(ValueError, match="jump_probs"):
        slot48.save_val_probs_npz(tmp_path / "e.npz", [base], [hs_pred], jump_probs=[])


def test_score_hold_event_predictions_compact_uint8_int8_parity() -> None:
    import dataclasses

    base = _chart_with_holds()
    hd_slots = np.full((8, constants.N_SLOTS), -100, dtype=np.int64)
    hd_slots[0, 0] = 2
    jmp_slots = np.zeros((8, constants.N_SLOTS), dtype=np.float32)
    jmp_slots[1, 0] = 1.0
    act_slots = np.zeros((8, constants.N_SLOTS), dtype=np.float32)
    act_slots[0, 1:48] = 1.0

    chart_f32 = dataclasses.replace(
        base,
        active_hold_slots=act_slots,
        jump_slots=jmp_slots,
        hold_dur_slots=hd_slots,
    )
    chart_compact = dataclasses.replace(
        chart_f32,
        slots=chart_f32.slots.astype(np.uint8),
        hold_start_slots=chart_f32.hold_start_slots.astype(np.uint8),  # type: ignore[union-attr]
        hold_end_slots=chart_f32.hold_end_slots.astype(np.uint8),  # type: ignore[union-attr]
        active_hold_slots=act_slots.astype(np.uint8),
        jump_slots=jmp_slots.astype(np.uint8),
        hold_dur_slots=hd_slots.astype(np.int8),
    )

    hs_pred = np.full((8, constants.N_SLOTS), 0.1, dtype=np.float32)
    hs_pred[0, 0] = 0.9
    he_pred = np.full((8, constants.N_SLOTS), 0.05, dtype=np.float32)
    he_pred[2, 0] = 0.85
    hd_logits = np.zeros((8, constants.N_SLOTS, 8), dtype=np.float32)
    hd_logits[0, 0, 2] = 4.0
    jmp_pred = np.zeros((8, constants.N_SLOTS), dtype=np.float32)
    jmp_pred[1, 0] = 0.9

    m_f32 = slot48.score_hold_event_predictions(
        [hs_pred],
        [he_pred],
        [chart_f32],
        hold_dur_preds=[hd_logits],
        jump_preds=[jmp_pred],
    )
    m_compact = slot48.score_hold_event_predictions(
        [hs_pred],
        [he_pred],
        [chart_compact],
        hold_dur_preds=[hd_logits],
        jump_preds=[jmp_pred],
    )
    import math

    assert m_compact.keys() == m_f32.keys()
    for key in m_f32:
        if math.isnan(m_f32[key]):
            assert math.isnan(m_compact[key]), key
        else:
            assert m_compact[key] == m_f32[key], key

    # Mixed compact + None aux chart uses uint8/int8 fallbacks without dtype mismatch.
    chart_none = dataclasses.replace(
        chart_compact,
        hold_start_slots=None,
        hold_end_slots=None,
        active_hold_slots=None,
        jump_slots=None,
        hold_dur_slots=None,
    )
    m_mixed = slot48.score_hold_event_predictions(
        [hs_pred, hs_pred],
        [he_pred, he_pred],
        [chart_compact, chart_none],
        hold_dur_preds=[hd_logits, hd_logits],
        jump_preds=[jmp_pred, jmp_pred],
    )
    assert m_mixed["hold_dur_top1_acc"] == 1.0
