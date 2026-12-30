from __future__ import annotations

import pathlib
import shutil
import types
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    evaluation,
    models,
    teacher_accumulator,
)
from stepcovnet.stage2 import (
    teacher_cache as tc,
)


def _chart(song_key: str, n_steps: int) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.arange(n_steps, dtype=np.float64) * 0.5,
        beats=np.arange(n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.zeros((n_steps,), dtype=np.float32),
        delta_beat_next=np.zeros((n_steps,), dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def _make_exp() -> config.SelectionExperimentConfig:
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="final_data/idx_muq.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            mert_file_suffix=".muq.npy",
            audio_radius=5,
            lazy_audio_cache_size=1,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            use_mert_attack_sustain=True,
        ),
        run=config.SelectionRunConfig(),
    )


def _save_meta_ckpt(path: pathlib.Path) -> None:
    torch.save(
        {
            "experiment": {
                "dataset": {"mert_file_suffix": ".muq.npy", "audio_radius": 5},
                "model": {
                    "model_type": constants.MODEL_TYPE_K4_ITGPT,
                    "use_mert_attack_sustain": True,
                },
            }
        },
        path,
    )


def test_single_wave_cuda_move_once_memmap_and_callback(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exp_as = _make_exp()
    ckpts = [tmp_path / f"final_data_w{i}.pt" for i in range(3)]
    for p in ckpts:
        _save_meta_ckpt(p)

    class _RecordingMdl(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moves: list[str] = []

        def to(self, *args: object, **_kw: object) -> _RecordingMdl:
            self.moves.append(str(args[0]))
            return self

    class _FakeCudaDev:
        type = "cuda"

        def __str__(self) -> str:
            return "cuda:0"

    mdls = [_RecordingMdl() for _ in range(3)]
    wave_allocs: list[teacher_accumulator.LogitsAccumulator] = []
    cb_events: list[tuple[int, str, bool]] = []
    orig_alloc = teacher_accumulator.allocate_logits_accumulator

    def _spy_alloc(*a: object, **kw: object) -> teacher_accumulator.LogitsAccumulator:
        acc = orig_alloc(*a, **kw)  # type: ignore[arg-type]
        assert acc.is_memmap is True
        wave_allocs.append(acc)
        return acc

    shard_bytes = 5 * constants.N_ARROW_CLASSES * 4
    with (
        mock.patch.object(
            shutil,
            "disk_usage",
            return_value=types.SimpleNamespace(
                total=shard_bytes * 10, used=0, free=shard_bytes * 4 + 1
            ),
            autospec=True,
        ),
        mock.patch.object(
            teacher_accumulator,
            "allocate_logits_accumulator",
            side_effect=_spy_alloc,
            autospec=True,
        ),
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            side_effect=[(m, exp_as, {}) for m in mdls],
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[
                _chart("final_data/song_a", 3),
                _chart("final_data/song_b", 2),
            ],
            autospec=True,
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=lambda _m, chs, *_a, **_kw: [
                np.zeros((c.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
                for c in chs
            ],
            autospec=True,
        ),
        mock.patch.object(torch.cuda, "empty_cache", autospec=True),
    ):
        tc.cache_selection_teacher_logits(
            [str(p) for p in ckpts],
            tmp_path / "wave_unused.npz",
            device=_FakeCudaDev(),  # type: ignore[arg-type]
            is_low_ram_fn=lambda: True,
            shard_output_paths=[tmp_path / f"w{i}.npz" for i in range(3)],
            on_shard_written=lambda idx, p, summary: cb_events.append(
                (idx, str(p), summary["checkpoints"] == [str(ckpts[idx])])
            ),
            use_amp=False,
        )

    out_wave = capsys.readouterr().out
    assert len(wave_allocs) == 3
    assert all(a.is_memmap is True for a in wave_allocs)
    assert "wave 1/2" in out_wave and "wave 2/2" in out_wave
    assert cb_events == [
        (0, str(tmp_path / "w0.npz"), True),
        (1, str(tmp_path / "w1.npz"), True),
        (2, str(tmp_path / "w2.npz"), True),
    ]
    # Wave 1 has 2 models -> swap per chunk across 2 chunks.
    assert mdls[0].moves == ["cuda:0", "cpu", "cuda:0", "cpu"]
    assert mdls[1].moves == ["cuda:0", "cpu", "cuda:0", "cpu"]
    # Wave 2 has 1 model -> moved to cuda ONCE and restored to cpu ONCE in finally.
    assert mdls[2].moves == ["cuda:0", "cpu"]


def test_wave_eta_resets_after_upfront_precompute(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exp_as = _make_exp()
    ckpt_p = tmp_path / "final_data_eta.pt"
    _save_meta_ckpt(ckpt_p)

    class _FakeMdl(torch.nn.Module):
        def to(self, *_a: object, **_kw: object) -> _FakeMdl:
            return self

    fake_clock = {"t": 0.0}

    def _pre_slow(*_a: object, **_kw: object) -> None:
        fake_clock["t"] += 50.0

    def _pred_fast(
        _m: object, chs: list[datasets.SelectionChart], *_a: object, **_kw: object
    ) -> list[np.ndarray]:
        fake_clock["t"] += 1.0
        return [
            np.zeros((c.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
            for c in chs
        ]

    with (
        mock.patch.object(
            tc.time,
            "monotonic",
            side_effect=lambda: fake_clock["t"],
            autospec=True,
        ),
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            return_value=(_FakeMdl(), exp_as, {}),
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[
                _chart("final_data/song_a", 3),
                _chart("final_data/song_b", 2),
            ],
            autospec=True,
        ),
        mock.patch.object(
            datasets, "precompute_selection_aux", side_effect=_pre_slow, autospec=True
        ),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=_pred_fast,
            autospec=True,
        ),
    ):
        tc.cache_selection_teacher_logits(
            [str(ckpt_p)],
            tmp_path / "eta_check.npz",
            device="cpu",
            is_low_ram_fn=lambda: False,
            use_amp=False,
        )
    eta_out = capsys.readouterr().out
    assert "chunk 1/2 (1/2 charts, elapsed=1.0s, group_eta=1.0s)" in eta_out
