from __future__ import annotations

import numpy as np

from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants
from stepcovnet.stage1.evaluation import grounding


class _AudioMeanPredictor:
    """Predict slot 0 occupied strictly when beat audio mean exceeds 0.5."""

    def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
        del verbose
        audio = np.asarray(inputs["audio"], dtype=np.float32)  # type: ignore[index]
        beat_means = audio.mean(axis=tuple(range(2, audio.ndim)))
        pred = np.full(
            (audio.shape[0], audio.shape[1], constants.N_SLOTS),
            0.05,
            dtype=np.float32,
        )
        pred[:, :, 0] = np.where(beat_means > 0.5, 0.95, 0.05)
        return pred


def _mert_chart(
    *,
    n_beats: int = 8,
    active: list[int] | None = None,
    feat_dim: int = 8,
    dtype: type[np.floating] = np.float32,
    song_key: str = "pack/ground_song",
) -> ddcl_datasets.DdclChart:
    """Build a synthetic MERT chart whose audio energy aligns with active beats."""
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    act = [b for b in ([0, 2, 5, 7] if active is None else active) if b < n_beats]
    for b in act:
        slots[b, 0] = 1.0
    audio = np.zeros((n_beats, constants.N_FRAMES_PER_BEAT, feat_dim), dtype=dtype)
    for b in act:
        audio[b] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 120.0
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="hard",
        meter=9,
        beat_audio=audio,
        stream=stream,
        slots=slots,
        memlen=0,
        offset_sec=0.0,
        bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        gt_times_sec=np.asarray([0.5 * b for b in act], dtype=np.float64),
    )


def test_public_all_exports_only() -> None:
    """``grounding.__all__`` contains only public symbols."""
    assert grounding.__all__
    assert all(not name.startswith("_") for name in grounding.__all__)


def test_evaluate_audio_grounding_detects_drop_on_silence_and_shuffle() -> None:
    """Silence and beat shuffling sharply drop ``slot_f1_at_05`` for grounded models."""
    chart = _mert_chart()
    rep = grounding.evaluate_audio_grounding(
        _AudioMeanPredictor(), [chart], max_beats=16
    )
    assert rep.conditions["none"].slot_f1_at_05 == 1.0
    assert rep.conditions["zeros"].slot_f1_at_05 == 0.0
    assert rep.slot_f1_drop_zeros == 1.0
    assert rep.slot_f1_drop_shuffle > 0.0


def test_evaluate_audio_grounding_batched_parity_and_zero_extra_lazy_io() -> None:
    """Batched grounding matches bs=1 bit-identically with zero extra lazy loads on zeros."""
    import torch
    from torch import nn

    class _AudioMeanModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.seen_batches: list[int] = []
            self.beat_vocab_size = 2
            self.register_buffer(
                "beat_vocab_patterns",
                torch.zeros((2, constants.N_SLOTS), dtype=torch.float32),
            )

        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            audio = inputs["audio"]
            self.seen_batches.append(int(audio.shape[0]))
            beat_means = audio.mean(dim=(2, 3))
            out = torch.full(
                (audio.shape[0], audio.shape[1], constants.N_SLOTS),
                0.05,
                dtype=torch.float32,
                device=audio.device,
            )
            out[:, :, 0] = torch.where(beat_means > 0.5, 0.95, 0.05)
            return out

        def forward_with_aux(
            self, inputs: dict[str, torch.Tensor]
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            probs = self.forward(inputs)
            logits = torch.logit(probs.clamp(1e-4, 1.0 - 1e-4))
            b_sz, t_len = int(probs.shape[0]), int(probs.shape[1])
            return logits, {
                "beat_vocab_logits": torch.zeros(
                    (b_sz, t_len, 2), dtype=torch.float32, device=probs.device
                )
            }

    load_calls = 0
    # Heterogeneous beat lengths + distinct active patterns to test length-bucketing and seed order.
    specs = [
        (6, [0, 3, 5]),
        (8, [1, 2, 6]),
        (10, [0, 4, 7, 9]),
        (12, [2, 5, 8, 11]),
        (7, [0, 1, 4]),
    ]

    def _make_lazy_chart(
        idx: int, n_b: int, active: list[int]
    ) -> ddcl_datasets.DdclChart:
        base = _mert_chart(n_beats=n_b, active=active, song_key=f"pack/lazy_song_{idx}")
        audio_arr = base.beat_audio.copy()

        def _loader() -> np.ndarray:
            nonlocal load_calls
            load_calls += 1
            return audio_arr

        return ddcl_datasets.DdclChart(
            song_key=base.song_key,
            difficulty="hard",
            meter=9,
            beat_audio=np.empty(0, dtype=np.float32),
            stream=base.stream,
            slots=base.slots,
            memlen=0,
            offset_sec=0.0,
            bpm_segments=base.bpm_segments,
            gt_times_sec=base.gt_times_sec,
            _beat_audio_loader=_loader,
        )

    charts = [_make_lazy_chart(i, n_b, act) for i, (n_b, act) in enumerate(specs)]
    none_preds = [np.asarray(c.slots, dtype=np.float32) for c in charts]

    m_bs1 = _AudioMeanModule()
    rep1 = grounding.evaluate_audio_grounding(
        m_bs1,
        charts,
        max_beats=16,
        seed=7,
        batch_size=0,  # <= 0 clamps cleanly to 1
        none_predictions=none_preds,
    )
    # 5 loads for shuffle + ZERO extra loads for zeros = 5 total!
    assert load_calls == 5
    assert m_bs1.seen_batches == [1] * 10

    load_calls = 0
    m_bs4 = _AudioMeanModule()
    rep4 = grounding.evaluate_audio_grounding(
        m_bs4,
        charts,
        max_beats=16,
        seed=7,
        batch_size=4,
        none_predictions=none_preds,
    )
    assert load_calls == 5
    assert m_bs4.seen_batches == [4, 1, 4, 1]
    assert rep4 == rep1

    # none_predictions=None runs full-split single batched call for "none", then chunked shuffle/zeros.
    # Note: pack_charts_numpy inspects the first chart per batch for shape (2 batches -> +2 calls on
    # a bare uncached loader), plus 5 loads for shuffle, and ZERO extra loads for zeros.
    load_calls = 0
    m_none_bs1 = _AudioMeanModule()
    rep_none_bs1 = grounding.evaluate_audio_grounding(
        m_none_bs1,
        charts,
        max_beats=16,
        seed=7,
        batch_size=1,
    )
    load_calls = 0
    m_none = _AudioMeanModule()
    rep_none = grounding.evaluate_audio_grounding(
        m_none,
        charts,
        max_beats=16,
        seed=7,
        batch_size=4,
    )
    assert load_calls == 12
    assert m_none.seen_batches == [4, 1, 4, 1, 4, 1]
    assert rep_none == rep_none_bs1
    assert rep_none.conditions["none"].slot_f1_at_05 == 1.0
    assert rep_none.conditions["zeros"].slot_f1_at_05 == 0.0

    # Aux decoding path (beat_vocab_blend_weight > 0) matches bs=1 parity and streams in chunks.
    load_calls = 0
    m_aux_bs1 = _AudioMeanModule()
    rep_aux_bs1 = grounding.evaluate_audio_grounding(
        m_aux_bs1,
        charts,
        max_beats=16,
        seed=7,
        batch_size=1,
        none_predictions=none_preds,
        beat_vocab_blend_weight=0.2,
    )
    load_calls = 0
    m_aux = _AudioMeanModule()
    rep_aux = grounding.evaluate_audio_grounding(
        m_aux,
        charts,
        max_beats=16,
        seed=7,
        batch_size=3,
        none_predictions=none_preds,
        beat_vocab_blend_weight=0.2,
    )
    assert load_calls == 5
    assert m_aux.seen_batches == [3, 2, 3, 2]
    assert rep_aux == rep_aux_bs1
    assert rep_aux.conditions["zeros"].slot_f1_at_05 == 0.0

    # Non-nn.Module SlotPredictor falls back cleanly even when batch_size > 1, with 0 extra loads
    # on zeros and no redundant load during none when none_predictions=None.
    load_calls = 0
    rep_pred = grounding.evaluate_audio_grounding(
        _AudioMeanPredictor(),
        charts,
        max_beats=16,
        seed=7,
        batch_size=4,
        none_predictions=none_preds,
    )
    assert load_calls == 5
    assert rep_pred == rep1

    load_calls = 0
    rep_pred_none = grounding.evaluate_audio_grounding(
        _AudioMeanPredictor(),
        charts,
        max_beats=16,
        seed=7,
        batch_size=4,
    )
    # 5 loads for none (once inside predict_chart_slots) + 5 for shuffle + 0 for zeros = 10.
    assert load_calls == 10
    assert rep_pred_none == rep_none


def test_corrupt_chart_audio_lazy_zero_spec_edge_cases() -> None:
    """Verify corrupt_chart_audio handles eager, partial/empty spec, heterogeneous dtypes, and duck-typed charts."""
    from stepcovnet.slot48 import eval as slot48_eval

    # 1. Heterogeneous charts (eager 0-beat 1D, lazy float16 dim=4, lazy float32 dim=8) never poison each other.
    eager_empty = ddcl_datasets.DdclChart(
        song_key="pack/empty",
        difficulty="hard",
        meter=1,
        beat_audio=np.empty(0, dtype=np.float32),
        stream=np.zeros((0, ddcl_constants.STREAM_DIM), dtype=np.float32),
        slots=np.zeros((0, constants.N_SLOTS), dtype=np.float32),
        memlen=0,
    )
    c16_base = _mert_chart(n_beats=6, feat_dim=4, dtype=np.float16, song_key="pack/f16")
    c32_base = _mert_chart(n_beats=8, feat_dim=8, dtype=np.float32, song_key="pack/f32")
    c16_loads = 0
    c32_loads = 0

    def _load16() -> np.ndarray:
        nonlocal c16_loads
        c16_loads += 1
        return c16_base.beat_audio.copy()

    def _load32() -> np.ndarray:
        nonlocal c32_loads
        c32_loads += 1
        return c32_base.beat_audio.copy()

    c16 = ddcl_datasets.DdclChart(
        song_key=c16_base.song_key,
        difficulty="hard",
        meter=9,
        beat_audio=np.empty(0, dtype=np.float32),
        stream=c16_base.stream,
        slots=c16_base.slots,
        memlen=0,
        _beat_audio_loader=_load16,
    )
    c32 = ddcl_datasets.DdclChart(
        song_key=c32_base.song_key,
        difficulty="hard",
        meter=9,
        beat_audio=np.empty(0, dtype=np.float32),
        stream=c32_base.stream,
        slots=c32_base.slots,
        memlen=0,
        _beat_audio_loader=_load32,
    )
    spec_map: dict[int, tuple[tuple[int, ...], np.dtype]] = {}
    for idx, ch in enumerate((eager_empty, c16, c32)):
        shuf = grounding._corrupt_chart_for_grounding(
            ch, idx, "shuffle", seed=idx, per_chart_zero_spec=spec_map
        )
        assert object.__getattribute__(shuf, "_beat_audio_loader") is None
    assert 0 not in spec_map  # 1D empty placeholder never populates spec_map
    assert c16_loads == 1 and c32_loads == 1

    z0 = grounding._corrupt_chart_for_grounding(
        eager_empty, 0, "zeros", seed=0, per_chart_zero_spec=spec_map
    )
    z16 = grounding._corrupt_chart_for_grounding(
        c16, 1, "zeros", seed=1, per_chart_zero_spec=spec_map
    )
    z32 = grounding._corrupt_chart_for_grounding(
        c32, 2, "zeros", seed=2, per_chart_zero_spec=spec_map
    )
    assert c16_loads == 1 and c32_loads == 1  # zero extra loads!
    assert z0.beat_audio.shape == (0,)
    assert z16.beat_audio.shape == (6, constants.N_FRAMES_PER_BEAT, 4)
    assert z16.beat_audio.dtype == np.float16
    assert z32.beat_audio.shape == (8, constants.N_FRAMES_PER_BEAT, 8)
    assert z32.beat_audio.dtype == np.float32
    assert object.__getattribute__(z16, "_beat_audio_loader") is None

    # 2. Eager non-empty chart ignores zero_audio_shape_tail/dtype; empty tail=() or partial args fall back safely.
    eager_z = slot48_eval.corrupt_chart_audio(
        c32_base,
        "zeros",
        zero_audio_shape_tail=(1, 1),
        zero_audio_dtype=np.float16,
    )
    assert eager_z.beat_audio.shape == c32_base.beat_audio.shape
    assert eager_z.beat_audio.dtype == c32_base.beat_audio.dtype

    partial_z = slot48_eval.corrupt_chart_audio(
        c16, "zeros", zero_audio_shape_tail=(), zero_audio_dtype=np.float16
    )
    assert c16_loads == 2  # empty tail safely ignored -> fell back to loader
    assert partial_z.beat_audio.shape == c16_base.beat_audio.shape

    partial_z2 = slot48_eval.corrupt_chart_audio(
        c16, "zeros", zero_audio_shape_tail=(constants.N_FRAMES_PER_BEAT, 4)
    )
    assert c16_loads == 3  # missing dtype safely ignored -> fell back to loader
    assert partial_z2.beat_audio.shape == c16_base.beat_audio.shape

    # 3. _is_lazy_empty_chart safely returns False on duck-typed object, non-ndarray beat_audio,
    #    and lazy 1D empty loaders never populate per_chart_zero_spec.
    assert slot48_eval._is_lazy_empty_chart(object()) is False  # type: ignore[arg-type]

    class _NonArrayLazy:
        beat_audio = []
        _beat_audio_loader = staticmethod(lambda: np.empty(0, dtype=np.float32))

    assert slot48_eval._is_lazy_empty_chart(_NonArrayLazy()) is False  # type: ignore[arg-type]

    lazy_1d_empty = ddcl_datasets.DdclChart(
        song_key="pack/lazy_empty",
        difficulty="hard",
        meter=1,
        beat_audio=np.empty(0, dtype=np.float32),
        stream=np.zeros((0, ddcl_constants.STREAM_DIM), dtype=np.float32),
        slots=np.zeros((0, constants.N_SLOTS), dtype=np.float32),
        memlen=0,
        _beat_audio_loader=lambda: np.empty(0, dtype=np.float32),
    )
    spec_1d: dict[int, tuple[tuple[int, ...], np.dtype]] = {}
    _ = grounding._corrupt_chart_for_grounding(
        lazy_1d_empty, 0, "shuffle", seed=0, per_chart_zero_spec=spec_1d
    )
    assert 0 not in spec_1d
