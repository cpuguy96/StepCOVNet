"""Tests for generate.py / preset parity on fast_jack_max_ms and fourgram_rep_penalty."""

from __future__ import annotations

import pathlib
import types
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet import beat_tracking, generator
from stepcovnet.generator import arrow_models, pipeline, pipeline_pack, presets
from stepcovnet.generator import cli as gen_cli
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2.evaluation import sampling


class _FakeOnset(nn.Module):
    audio_feature_type = "mert"
    n_enc_layers = 1

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _FakeArrow(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _make_arrow_wrap() -> arrow_models.SelectionArrowModelWrapper:
    exp = selection_config.SelectionExperimentConfig(
        dataset=selection_config.SelectionDatasetConfig(
            training_index_path="dummy.json", audio_feature_type="none"
        ),
        model=selection_config.SelectionModelConfig(),
        run=selection_config.SelectionRunConfig(),
    )
    return arrow_models.SelectionArrowModelWrapper(model=_FakeArrow(), experiment=exp)


def test_presets_and_cli_accept_fast_jack_max_ms_and_fourgram_rep_penalty(
    tmp_path: pathlib.Path,
) -> None:
    assert "selection_fast_jack_max_ms" in presets.VALID_DECODING_KEYS
    assert "selection_fourgram_rep_penalty" in presets.VALID_DECODING_KEYS

    audio_file = tmp_path / "song.ogg"
    audio_file.write_bytes(b"")
    args = gen_cli.PARSER.parse_args(
        [
            "--audio_path",
            str(audio_file),
            "--selection_fast_jack_max_ms",
            "140.0",
            "--selection_fourgram_rep_penalty",
            "0.75",
        ]
    )
    assert args.selection_fast_jack_max_ms == pytest.approx(140.0)
    assert args.selection_fourgram_rep_penalty == pytest.approx(0.75)

    # Exercise CLI validation & forwarding into generator.generate_output_data.
    with (
        mock.patch.object(gen_cli.wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            gen_cli.stage1_inference,
            "load_onset_models_auto",
            return_value=_FakeOnset(),
            autospec=True,
        ),
        mock.patch.object(
            gen_cli.generator,
            "load_arrow_models_auto",
            return_value=_make_arrow_wrap(),
            autospec=True,
        ),
        mock.patch.object(
            gen_cli.generator,
            "generate_output_data",
            return_value={"title": "Song"},
            autospec=True,
        ) as mock_gen,
        mock.patch.object(
            gen_cli.generator,
            "export_stepmania_song_folder",
            return_value=types.SimpleNamespace(song_dir=tmp_path / "out"),
            autospec=True,
        ),
    ):
        gen_cli.main(
            [
                "--audio_path",
                str(audio_file),
                "--onset_model_paths",
                "onset.pt",
                "--arrow_model_paths",
                "arrow.pt",
                "--output_dir",
                str(tmp_path / "out"),
                "--device",
                "cpu",
                "--selection_fast_jack_max_ms",
                "140.0",
                "--selection_fourgram_rep_penalty",
                "0.75",
            ]
        )
    assert mock_gen.call_count == 1
    assert mock_gen.call_args.kwargs["selection_fast_jack_max_ms"] == pytest.approx(
        140.0
    )
    assert mock_gen.call_args.kwargs["selection_fourgram_rep_penalty"] == pytest.approx(
        0.75
    )


def test_generate_output_data_activates_fast_jack_max_ms_and_fourgram_guard_scopes() -> (
    None
):
    meta_stub = pipeline.audio_metadata.AudioMetadata(title="Song", artist="Artist")
    sib_stub = pipeline.media.SiblingMedia()
    onset_stub = _FakeOnset()
    arrow_stub = _make_arrow_wrap()
    seen_pack: list[tuple[float, float, float, float]] = []

    def _fake_pack(**_kw: object) -> dict[str, object]:
        ft = sampling.get_active_fast_transition_guard()
        fg = sampling.get_active_fourgram_rep_guard()
        seen_pack.append(
            (
                ft.fast_jack_penalty,
                ft.fast_jump_overlap_penalty,
                ft.max_dt_sec,
                fg.penalty,
            )
        )
        return {"ok": True}

    with (
        mock.patch.object(
            pipeline.audio_metadata,
            "read_audio_metadata",
            return_value=meta_stub,
            autospec=True,
        ),
        mock.patch.object(
            pipeline.media,
            "discover_sibling_media",
            return_value=sib_stub,
            autospec=True,
        ),
        mock.patch.object(
            pipeline_pack,
            "generate_pack_output_data",
            side_effect=_fake_pack,
            autospec=True,
        ),
    ):
        out = pipeline.generate_output_data(
            audio_path="song.ogg",
            song_title="Song",
            bpm=150,
            onset_model=onset_stub,
            arrow_model=arrow_stub,
            all_difficulties=True,
            selection_fast_jack_penalty=0.5,
            selection_fast_jump_overlap_penalty=0.75,
            selection_fast_jack_max_ms=140.0,
            selection_fourgram_rep_penalty=1.25,
        )
    assert out == {"ok": True}
    assert seen_pack == [(0.5, 0.75, pytest.approx(0.14), 1.25)]

    # Single-chart path also activates both scopes cleanly.
    seen_single: list[tuple[float, float, float, float]] = []
    grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    preloaded = generator.PreloadedSelectionAudio(
        sel_pair=None, sel_ens=None, song_audio=None, song_audio_map={}
    )

    def _fake_predict(*_args: object, **_kw: object) -> list[tuple[float, str]]:
        ft = sampling.get_active_fast_transition_guard()
        fg = sampling.get_active_fourgram_rep_guard()
        seen_single.append(
            (
                ft.fast_jack_penalty,
                ft.fast_jump_overlap_penalty,
                ft.max_dt_sec,
                fg.penalty,
            )
        )
        return [(0.5, "1000"), (1.0, "0001")]

    with (
        mock.patch.object(
            pipeline.audio_metadata,
            "read_audio_metadata",
            return_value=meta_stub,
            autospec=True,
        ),
        mock.patch.object(
            pipeline.media,
            "discover_sibling_media",
            return_value=sib_stub,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_onsets_from_audio",
            return_value=(np.array([0.5, 1.0], dtype=np.float64), grid),
            autospec=True,
        ),
        mock.patch.object(
            generator,
            "preload_selection_audio_for_song",
            return_value=preloaded,
            autospec=True,
        ),
        mock.patch.object(
            pipeline,
            "predict_notes_for_onsets",
            side_effect=_fake_predict,
            autospec=True,
        ),
        mock.patch.object(
            pipeline,
            "safe_estimate_sample_preview",
            return_value=(0.0, 10.0),
            autospec=True,
        ),
    ):
        pipeline.generate_output_data(
            audio_path="song.ogg",
            song_title="Song",
            bpm=120,
            onset_model=onset_stub,
            arrow_model=arrow_stub,
            all_difficulties=False,
            selection_fast_jack_penalty=0.5,
            selection_fast_jump_overlap_penalty=0.75,
            selection_fast_jack_max_ms=135.0,
            selection_fourgram_rep_penalty=0.9,
        )
    assert seen_single == [(0.5, 0.75, pytest.approx(0.135), 0.9)]
