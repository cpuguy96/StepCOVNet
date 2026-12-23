"""Tests for generate.py / preset parity on fast_jack_max_ms and fourgram_rep_penalty."""

from __future__ import annotations

import json
import pathlib
import types
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet import beat_tracking, generator
from stepcovnet.generator import (
    arrow_models,
    pack_decode_solo,
    pipeline,
    pipeline_pack,
    presets,
    selection_audio,
)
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


def test_pack_decode_solo_fallback_applies_fast_jack_max_ms_and_fourgram_guard() -> (
    None
):
    grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    onsets = np.array([0.5, 1.0], dtype=np.float64)
    wrap = _make_arrow_wrap()
    loaded = selection_audio.PreloadedSelectionAudio(
        sel_pair=(wrap.model, wrap.experiment),
        sel_ens=None,
        song_audio=None,
        song_audio_map={},
    )
    seen_guards: list[tuple[float, float, float]] = []

    def _fake_batched(*_a: object, **_kw: object) -> list[np.ndarray]:
        ft = sampling.get_active_fast_transition_guard()
        fg = sampling.get_active_fourgram_rep_guard()
        tg = sampling.get_active_trill_guard()
        seen_guards.append((ft.max_dt_sec, fg.penalty, tg.penalty))
        charts = _a[1]
        assert isinstance(charts, list)
        return [np.array([64, 1], dtype=np.int64) for _ in charts]

    with mock.patch.object(
        pack_decode_solo.selection_eval,
        "generate_charts_autoregressive_batched",
        side_effect=_fake_batched,
        autospec=True,
    ):
        for ovr in (
            {
                "fast_jack_max_ms": 140.0,
                "fourgram_rep_penalty": 0.35,
                "trill_penalty": 0.9,
            },
            {},
        ):
            generator.decode_pack_arrows_for_onsets(
                [(onsets, "Challenge", 10, 0.5)],
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=loaded,
                per_chart_decoding=[ovr],
                compile_selection_step=False,
                selection_greedy=True,
                seed=42,
            )
    assert seen_guards[0] == (
        pytest.approx(0.14),
        pytest.approx(0.35),
        pytest.approx(0.9),
    )
    assert seen_guards[1] == (
        pytest.approx(sampling.DEFAULT_FAST_JACK_MAX_MS / 1000.0),
        0.0,
        0.0,
    )


def test_presets_intro_weight_roundtrip_and_guard_validation(
    tmp_path: pathlib.Path,
) -> None:
    s1 = tmp_path / "s1.pt"
    s2 = tmp_path / "s2.pt"
    s1.write_bytes(b"a")
    s2.write_bytes(b"b")
    payload = {
        "schema_version": 1,
        "name": "roundtrip",
        "version": "v1",
        "description": "test",
        "stage1": {
            "models": [
                {"path": str(s1), "weight": 0.6, "intro_weight": 0.4},
                {"path": str(s1), "weight": 0.4, "intro_weight": 0.6},
            ]
        },
        "stage2": {
            "models": [{"path": str(s2), "weight": 1.0}],
            "decoding": {
                "selection_fast_jack_penalty": 0.5,
                "selection_fast_jump_overlap_penalty": 0.5,
                "selection_fast_jack_max_ms": 140.0,
                "selection_fourgram_rep_penalty": 0.25,
                "selection_trill_penalty": 1.0,
            },
        },
    }
    p_path = tmp_path / "ok.json"
    p_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = presets.load_preset(p_path)
    as_dict = presets.preset_to_dict(loaded)
    assert as_dict["stage1"]["models"][0]["intro_weight"] == pytest.approx(0.4)
    assert as_dict["stage1"]["models"][1]["intro_weight"] == pytest.approx(0.6)
    out_path = tmp_path / "saved.json"
    presets.save_preset(loaded, out_path)
    reloaded = presets.load_preset(out_path)
    assert [m.intro_weight for m in reloaded.stage1.models] == pytest.approx([0.4, 0.6])
    assert reloaded.stage2.decoding["selection_fourgram_rep_penalty"] == pytest.approx(
        0.25
    )

    for bad_key, bad_val, err_pat in (
        ("selection_fast_jack_penalty", -0.1, "selection_fast_jack_penalty"),
        (
            "selection_fast_jump_overlap_penalty",
            -0.5,
            "selection_fast_jump_overlap_penalty",
        ),
        ("selection_fast_jack_max_ms", 0.0, "fast_jack_max_ms"),
        ("selection_fourgram_rep_penalty", -0.2, "fourgram_rep_penalty"),
    ):
        bad_payload = json.loads(json.dumps(payload))
        bad_payload["stage2"]["decoding"][bad_key] = bad_val
        bp = tmp_path / f"bad_{bad_key}.json"
        bp.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError, match=err_pat):
            presets.load_preset(bp)

    nan_iw = json.loads(json.dumps(payload))
    nan_iw["stage1"]["models"][0]["intro_weight"] = float("inf")
    np_path = tmp_path / "inf_iw.json"
    np_path.write_text(json.dumps(nan_iw, allow_nan=True), encoding="utf-8")
    with pytest.raises(ValueError, match="intro_weight"):
        presets.load_preset(np_path)
