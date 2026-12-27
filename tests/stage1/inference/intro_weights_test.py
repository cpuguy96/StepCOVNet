from __future__ import annotations

import json
import pathlib
import types
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import cli as e2e_cli
from stepcovnet.e2e_eval import eval_cli, eval_cli_helpers
from stepcovnet.e2e_eval.forensics import forensic_miner_io
from stepcovnet.generator import cli as gen_cli
from stepcovnet.generator import preset_loading, presets
from stepcovnet.stage1.inference import (
    ensemble,
    loaders,
    predict_audio,
    predict_mert,
)


class _ConstSlotModel(torch.nn.Module):
    """Minimal Stage-1 stub returning constant slot probabilities."""

    def __init__(self, prob_val: float) -> None:
        super().__init__()
        self.prob_val = float(prob_val)
        self.n_frames_per_beat = 48
        self.max_beats = 64
        self.mert_cache_suffix = ".mert.npy"
        self.hold_event_head = False
        self.jump_event_head = False

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = inputs["beat_audio"]
        b, t = int(x.shape[0]), int(x.shape[1])
        return torch.full((b, t, 48), self.prob_val, dtype=torch.float32)


def test_load_onset_models_auto_intro_weights_validation_and_norm(
    tmp_path: pathlib.Path,
) -> None:
    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    p1.write_bytes(b"a")
    p2.write_bytes(b"b")
    m1 = _ConstSlotModel(0.1)
    m2 = _ConstSlotModel(0.9)

    with pytest.raises(ValueError, match="intro_beats"):
        loaders.load_onset_models_auto([p1, p2], intro_beats=-1)
    with pytest.raises(ValueError, match="intro_beats"):
        loaders.load_onset_models_auto([p1, p2], intro_beats=True)

    with mock.patch.object(
        loaders,
        "load_onset_model_auto",
        side_effect=[m1, m1, m2, m1, m2],
        autospec=True,
    ):
        single = loaders.load_onset_models_auto(
            p1, weights=[1.0], intro_weights=[1.0], device="cpu"
        )
        assert single is m1

        ens = loaders.load_onset_models_auto(
            [p1, p2],
            weights=[0.8, 0.2],
            intro_weights=[1.0, 3.0],
            intro_beats=8,
            device="cpu",
        )
        assert isinstance(ens, loaders.OnsetEnsembleModelWrapper)
        assert ens.intro_weights == pytest.approx((0.25, 0.75))
        assert ens.intro_beats == 8

        ens_none = loaders.load_onset_models_auto([p1, p2], device="cpu")
        assert ens_none.intro_weights is None
        assert ens_none.intro_beats == loaders.DEFAULT_INTRO_BEATS


def test_resolve_ensemble_intro_weights_cases() -> None:
    m1, m2 = _ConstSlotModel(0.1), _ConstSlotModel(0.9)
    ens_none = loaders.OnsetEnsembleModelWrapper(models=(m1, m2), weights=(0.5, 0.5))
    assert ensemble.resolve_ensemble_intro_weights(ens_none) is None

    ens_zero_beats = loaders.OnsetEnsembleModelWrapper(
        models=(m1, m2),
        weights=(0.5, 0.5),
        intro_weights=(0.2, 0.8),
        intro_beats=0,
    )
    assert ensemble.resolve_ensemble_intro_weights(ens_zero_beats) is None

    ens_bad_len = loaders.OnsetEnsembleModelWrapper(
        models=(m1, m2),
        weights=(0.5, 0.5),
        intro_weights=(1.0,),
    )
    with pytest.raises(ValueError, match="intro_weights"):
        ensemble.resolve_ensemble_intro_weights(ens_bad_len)

    ens_ok = loaders.OnsetEnsembleModelWrapper(
        models=(m1, m2),
        weights=(0.8, 0.2),
        intro_weights=(2.0, 6.0),
        intro_beats=4,
    )
    assert ensemble.resolve_ensemble_intro_weights(ens_ok) == pytest.approx(
        (0.25, 0.75)
    )


def _fake_predict_member_presets(
    member_model: _ConstSlotModel,
    *,
    preset_specs: list[tuple[str, int, np.ndarray, np.ndarray]],
    **kwargs: object,
) -> tuple[list[np.ndarray], None, None, None]:
    del kwargs
    probs = [
        np.full((int(spec[2].shape[0]), 48), member_model.prob_val, dtype=np.float32)
        for spec in preset_specs
    ]
    return probs, None, None, None


def test_predict_audio_and_mert_apply_intro_weights_only_to_leading_beats() -> None:
    m_frozen = _ConstSlotModel(0.2)
    m_intro = _ConstSlotModel(0.8)
    m_zero = _ConstSlotModel(0.5)
    n_beats = 10
    beat_times = np.arange(n_beats, dtype=np.float64) * 0.5
    grid = beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=beat_times[::4],
        bpm=120.0,
        tracker="oracle",
    )
    mert = np.ones((n_beats, 48, 4), dtype=np.float32)
    preset = loaders.DifficultyPreset(
        name="Challenge", meter=10, target_density=1.0, allowed_slots=loaders.SLOTS_16TH
    )

    ens_intro = loaders.OnsetEnsembleModelWrapper(
        models=(m_frozen, m_intro, m_zero),
        weights=(0.8, 0.2, 0.0),
        intro_weights=(0.25, 0.75, 0.0),
        intro_beats=4,
    )
    # 1) predict_itgpt_onsets_for_mert: leading 4 beats = 0.25*0.2 + 0.75*0.8 = 0.65 >= 0.5,
    #    remaining 6 beats = 0.8*0.2 + 0.2*0.8 = 0.32 < 0.5 -> only beats 0..3 fire!
    out_mert_sp: dict[str, np.ndarray] = {}
    with mock.patch.object(
        ensemble,
        "predict_member_presets",
        side_effect=_fake_predict_member_presets,
        autospec=True,
    ):
        onsets_intro = predict_mert.predict_itgpt_onsets_for_mert(
            "test_song",
            mert,
            grid,
            ens_intro,
            difficulty="challenge",
            meter=10,
            max_beats=64,
            target_density=1.0,
            threshold=0.5,
            device="cpu",
            fallback_top_k=False,
            allowed_slots=frozenset({0}),
            align_downbeat=False,
            out_slot_probs=out_mert_sp,
        )
    np.testing.assert_allclose(onsets_intro, beat_times[:4], atol=1e-5)
    np.testing.assert_allclose(out_mert_sp["slot_probs"], 0.65, atol=1e-5)

    # Also cover intro_weights=None no-op in predict_itgpt_onsets_for_mert (all 0.32 -> 0 onsets)
    ens_noop = loaders.OnsetEnsembleModelWrapper(
        models=(m_frozen, m_intro), weights=(0.8, 0.2), intro_weights=None
    )
    with mock.patch.object(
        ensemble,
        "predict_member_presets",
        side_effect=_fake_predict_member_presets,
        autospec=True,
    ):
        onsets_noop = predict_mert.predict_itgpt_onsets_for_mert(
            "test_song",
            mert,
            grid,
            ens_noop,
            difficulty="challenge",
            meter=10,
            max_beats=64,
            target_density=1.0,
            threshold=0.5,
            device="cpu",
            fallback_top_k=False,
            allowed_slots=frozenset({0}),
            align_downbeat=False,
        )
    assert onsets_noop.size == 0

    # 2) predict_itgpt_pack_from_audio
    import stepcovnet.stage1.inference as s1_inf

    cap_audio_grids: dict[str, np.ndarray] = {}
    with (
        mock.patch.object(
            s1_inf,
            "prepare_beat_ssl_for_onset_model",
            return_value=(mert, {48: mert}, {(".mert.npy", 48): mert}),
            autospec=True,
        ),
        mock.patch.object(
            s1_inf, "extract_optional_spectral48", return_value=None, autospec=True
        ),
        mock.patch.object(
            s1_inf, "extract_optional_stems48", return_value=None, autospec=True
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_spectral48_44k",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_stems48_44k",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            s1_inf,
            "extract_optional_beat_this_act",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            s1_inf,
            "extract_optional_struct_bar",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            ensemble,
            "predict_member_presets",
            side_effect=_fake_predict_member_presets,
            autospec=True,
        ),
    ):
        predict_audio.predict_itgpt_pack_from_audio(
            "dummy.ogg",
            ens_intro,
            beat_grid=grid,
            difficulties=[preset],
            device="cpu",
            out_slot_prob_grids=cap_audio_grids,
            filter_silence=False,
            use_audio_density_prior=False,
        )
    p_audio = cap_audio_grids["Challenge"]
    np.testing.assert_allclose(p_audio[:4], 0.65, atol=1e-5)
    np.testing.assert_allclose(p_audio[4:], 0.32, atol=1e-5)

    # Also cover intro_weights=None branch in predict_itgpt_pack_from_audio
    cap_audio_noop: dict[str, np.ndarray] = {}
    with (
        mock.patch.object(
            s1_inf,
            "prepare_beat_ssl_for_onset_model",
            return_value=(mert, {48: mert}, {(".mert.npy", 48): mert}),
            autospec=True,
        ),
        mock.patch.object(
            s1_inf, "extract_optional_spectral48", return_value=None, autospec=True
        ),
        mock.patch.object(
            s1_inf, "extract_optional_stems48", return_value=None, autospec=True
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_spectral48_44k",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_stems48_44k",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            s1_inf, "extract_optional_beat_this_act", return_value=None, autospec=True
        ),
        mock.patch.object(
            s1_inf, "extract_optional_struct_bar", return_value=None, autospec=True
        ),
        mock.patch.object(
            ensemble,
            "predict_member_presets",
            side_effect=_fake_predict_member_presets,
            autospec=True,
        ),
    ):
        predict_audio.predict_itgpt_pack_from_audio(
            "dummy.ogg",
            ens_noop,
            beat_grid=grid,
            difficulties=[preset],
            device="cpu",
            out_slot_prob_grids=cap_audio_noop,
            filter_silence=False,
            use_audio_density_prior=False,
        )
    np.testing.assert_allclose(cap_audio_noop["Challenge"], 0.32, atol=1e-5)


def test_presets_preset_loading_and_cli_intro_weight_wiring(
    tmp_path: pathlib.Path,
) -> None:
    s1a = tmp_path / "s1a.pt"
    s1b = tmp_path / "s1b.pt"
    s2a = tmp_path / "s2a.pt"
    for p in (s1a, s1b, s2a):
        p.write_bytes(b"ckpt")

    bad_payload = {
        "schema_version": 1,
        "name": "bad",
        "version": "v0",
        "description": "bad",
        "stage1": {"models": [{"path": str(s1a), "weight": 1.0, "intro_weight": -0.1}]},
        "stage2": {"models": [{"path": str(s2a), "weight": 1.0}]},
    }
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="intro_weight"):
        presets.load_preset(bad_path)

    ok_payload = {
        "schema_version": 1,
        "name": "ok",
        "version": "v1",
        "description": "ok",
        "stage1": {
            "models": [
                {"path": str(s1a), "weight": 0.8, "intro_weight": 0.2},
                {"path": str(s1b), "weight": 0.2, "intro_weight": 0.8},
            ]
        },
        "stage2": {"models": [{"path": str(s2a), "weight": 1.0}]},
    }
    ok_path = tmp_path / "ok.json"
    ok_path.write_text(json.dumps(ok_payload), encoding="utf-8")
    loaded = presets.load_preset(ok_path)
    assert loaded.stage1.models[0].intro_weight == pytest.approx(0.2)
    assert loaded.stage1.models[1].intro_weight == pytest.approx(0.8)

    cli_defs = preset_loading.preset_cli_defaults(loaded, base_dir=tmp_path)
    assert cli_defs["onset_intro_weights"] == pytest.approx([0.2, 0.8])

    calls: list[dict[str, object]] = []
    fake_bt = types.SimpleNamespace(
        load_onset_models_auto=lambda paths, **kw: (
            calls.append({"paths": paths, **kw}) or "ENS"
        )
    )
    res = preset_loading.load_preset_stage1_model(
        loaded, device="cpu", beat_tracking_mod=fake_bt, base_dir=tmp_path
    )
    assert res == "ENS"
    assert calls[0]["intro_weights"] == pytest.approx([0.2, 0.8])

    # Fingerprint changes when onset_intro_weights changes
    fp_none = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(s1a), str(s1b)],
        onset_weights=[0.8, 0.2],
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
    )
    fp_iw = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(s1a), str(s1b)],
        onset_weights=[0.8, 0.2],
        onset_intro_weights=[0.2, 0.8],
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
    )
    assert fp_iw != fp_none

    # CLI validation catches misuse in both e2e_eval and generator parsers
    parser = eval_cli.build_parser()
    args_no_paths = parser.parse_args(
        ["--training_index_paths", "a.json", "--onset_intro_weights", "0.5", "0.5"]
    )
    with pytest.raises(SystemExit):
        eval_cli_helpers.validate_cli_args(parser, args_no_paths)

    args_bad_len = parser.parse_args(
        [
            "--training_index_paths",
            "a.json",
            "--onset_model_paths",
            str(s1a),
            str(s1b),
            "--onset_intro_weights",
            "1.0",
        ]
    )
    with pytest.raises(SystemExit):
        eval_cli_helpers.validate_cli_args(parser, args_bad_len)

    args_good = parser.parse_args(
        [
            "--training_index_paths",
            "a.json",
            "--onset_model_paths",
            str(s1a),
            str(s1b),
            "--onset_intro_weights",
            "0.2",
            "0.8",
        ]
    )
    eval_cli_helpers.validate_cli_args(parser, args_good)

    gen_args = gen_cli.PARSER.parse_args(
        [
            "--audio_path",
            "song.ogg",
            "--onset_model_paths",
            str(s1a),
            str(s1b),
            "--onset_intro_weights",
            "0.2",
            "0.8",
        ]
    )
    assert gen_args.onset_intro_weights == pytest.approx([0.2, 0.8])

    # Exercise generator/cli.py main() validation & forwarding for --onset_intro_weights
    with pytest.raises(SystemExit):
        gen_cli.main(
            [
                "--audio_path",
                "song.ogg",
                "--output_dir",
                str(tmp_path),
                "--onset_intro_weights",
                "0.5",
                "0.5",
            ]
        )
    with pytest.raises(SystemExit):
        gen_cli.main(
            [
                "--audio_path",
                "song.ogg",
                "--output_dir",
                str(tmp_path),
                "--onset_model_paths",
                str(s1a),
                str(s1b),
                "--onset_intro_weights",
                "1.0",
            ]
        )

    class _StopAfterLoadError(RuntimeError):
        pass

    gen_calls: list[dict[str, object]] = []

    def _capture_load(paths: object, **kw: object) -> object:
        gen_calls.append({"paths": paths, **kw})
        raise _StopAfterLoadError()

    with (
        mock.patch.object(
            gen_cli.wsl_gpu, "guard_pytorch_gpu_job", return_value=None, autospec=True
        ),
        mock.patch.object(
            gen_cli.stage1_inference,
            "load_onset_models_auto",
            side_effect=_capture_load,
            autospec=True,
        ),
        pytest.raises(_StopAfterLoadError),
    ):
        gen_cli.main(
            [
                "--audio_path",
                "song.ogg",
                "--output_dir",
                str(tmp_path),
                "--onset_model_paths",
                str(s1a),
                str(s1b),
                "--onset_intro_weights",
                "0.2",
                "0.8",
                "--device",
                "cpu",
            ]
        )
    assert gen_calls[-1]["intro_weights"] == pytest.approx([0.2, 0.8])

    # Exercise e2e_eval/cli.py main() forwarding for --onset_intro_weights
    e2e_calls: list[dict[str, object]] = []

    def _capture_e2e_load(paths: object, **kw: object) -> object:
        e2e_calls.append({"paths": paths, **kw})
        raise _StopAfterLoadError()

    with (
        mock.patch.object(
            e2e_cli.wsl_gpu, "bootstrap_gpu_script", return_value=None, autospec=True
        ),
        mock.patch.object(
            e2e_cli.wsl_gpu, "guard_pytorch_gpu_job", return_value=None, autospec=True
        ),
        mock.patch.object(
            e2e_cli.stage1_inference,
            "load_onset_models_auto",
            side_effect=_capture_e2e_load,
            autospec=True,
        ),
        pytest.raises(_StopAfterLoadError),
    ):
        e2e_cli.main(
            [
                "--training_index_paths",
                "a.json",
                "--onset_model_paths",
                str(s1a),
                str(s1b),
                "--arrow_model_path",
                str(s2a),
                "--onset_intro_weights",
                "0.2",
                "0.8",
                "--device",
                "cpu",
            ]
        )
    assert e2e_calls[-1]["intro_weights"] == pytest.approx([0.2, 0.8])

    # Also cover the False branch when --onset_intro_weights is omitted
    with (
        mock.patch.object(
            e2e_cli.wsl_gpu, "bootstrap_gpu_script", return_value=None, autospec=True
        ),
        mock.patch.object(
            e2e_cli.wsl_gpu, "guard_pytorch_gpu_job", return_value=None, autospec=True
        ),
        mock.patch.object(
            e2e_cli.stage1_inference,
            "load_onset_models_auto",
            side_effect=_capture_e2e_load,
            autospec=True,
        ),
        pytest.raises(_StopAfterLoadError),
    ):
        e2e_cli.main(
            [
                "--training_index_paths",
                "a.json",
                "--onset_model_paths",
                str(s1a),
                str(s1b),
                "--arrow_model_path",
                str(s2a),
                "--device",
                "cpu",
            ]
        )
    assert "intro_weights" not in e2e_calls[-1]

    # Verify forensic_miner_io.compute_onset_fingerprint_at_root matches bit-for-bit
    meta_base = {
        "onset_model_paths": [str(s1a), str(s1b)],
        "onset_weights": [0.8, 0.2],
    }
    meta_iw = {**meta_base, "onset_intro_weights": [0.2, 0.8]}
    dec_stub = {"threshold": 0.5, "beat_tracker": "auto", "snap_beats": True}
    fp_fm_base = forensic_miner_io.compute_onset_fingerprint_at_root(
        meta=meta_base, dec=dec_stub, data_root=None
    )
    fp_fm_iw = forensic_miner_io.compute_onset_fingerprint_at_root(
        meta=meta_iw, dec=dec_stub, data_root=None
    )
    assert fp_fm_base == fp_none
    assert fp_fm_iw == fp_iw
    assert fp_fm_iw != fp_fm_base
