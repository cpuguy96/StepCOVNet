from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import wave
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import e2e_eval, generator
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.core import wsl_gpu
from stepcovnet.e2e_eval import cli as e2e_cli
from stepcovnet.e2e_eval import eval_cli, eval_cli_helpers, stage2_packing
from stepcovnet.e2e_eval.sweeps import s1_cpu_sweep, s1_cpu_sweep_cli
from stepcovnet.generator import cli as generator_cli
from stepcovnet.generator import preset_loading, presets
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import combiner as s1_combiner
from stepcovnet.stage1.inference import loaders, member_cache, predict_mert


def test_preset_loading_and_validation_with_stage1_combiner(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cover presets.py:788, preset_loading.py:319-324, and sync_generation_models.py:167."""
    # Single-model JSON with combiner_path rejected by load_preset (presets.py:788)
    bad_single_json = tmp_path / "bad_single.json"
    bad_single_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "bad_single",
                "version": "1",
                "description": "d",
                "stage1": {
                    "models": [{"path": "a.pt", "weight": 1.0}],
                    "combiner_path": "comb.pt",
                },
                "stage2": {"models": [{"path": "s2.pt", "weight": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fewer than 2 models"):
        presets.load_preset(bad_single_json)

    # Valid 2-model preset with combiner_path loads & verifies SHA-256 (preset_loading.py:319-324)
    s1_a = tmp_path / "models/release/stage1/a.pt"
    s1_b = tmp_path / "models/release/stage1/b.pt"
    comb = tmp_path / "models/release/stage1_combiner/c.pt"
    s2_a = tmp_path / "models/release/stage2/a.pt"
    for p, content in (
        (s1_a, b"s1a"),
        (s1_b, b"s1b"),
        (comb, b"comb"),
        (s2_a, b"s2a"),
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)

    preset = presets.GenerationPreset(
        schema_version=presets.SCHEMA_VERSION,
        name="two_m_comb",
        version="2026.12.28-test",
        description="test",
        stage1=presets.Stage1Spec(
            models=(
                presets.ModelSpec(
                    path="models/release/stage1/a.pt",
                    weight=0.5,
                    sha256=preset_loading.compute_file_sha256(s1_a),
                ),
                presets.ModelSpec(
                    path="models/release/stage1/b.pt",
                    weight=0.5,
                    sha256=preset_loading.compute_file_sha256(s1_b),
                ),
            ),
            combiner_path="models/release/stage1_combiner/c.pt",
            combiner_sha256=preset_loading.compute_file_sha256(comb),
        ),
        stage2=presets.Stage2Spec(
            models=(
                presets.ModelSpec(
                    path="models/release/stage2/a.pt",
                    weight=1.0,
                    sha256=preset_loading.compute_file_sha256(s2_a),
                ),
            )
        ),
    )
    cfg_dir = tmp_path / "configs" / "generation"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    presets.save_preset(preset, cfg_dir / "two_m_comb.json")

    with mock.patch.object(
        stage1_inference,
        "load_onset_models_auto",
        return_value="mock-ens",
        autospec=True,
    ) as m_load:
        out_v = preset_loading.load_preset_stage1_model(
            preset, device="cpu", base_dir=tmp_path, verify_sha256=True
        )
        out_nv = preset_loading.load_preset_stage1_model(
            preset, device="cpu", base_dir=tmp_path, verify_sha256=False
        )
    assert out_v == "mock-ens" and out_nv == "mock-ens"
    assert m_load.call_args.kwargs["combiner_path"] == str(comb.resolve())

    # sync_generation_models collects stage1.combiner_path (sync_generation_models.py:167)
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from tools.release import promote_champion, sync_generation_models  # noqa: PLC0415

    collected = sync_generation_models.collect_preset_checkpoints(
        ["two_m_comb"], presets_dir=cfg_dir
    )
    by_rel = {e.rel_path: e for e in collected}
    assert "models/release/stage1_combiner/c.pt" in by_rel
    assert by_rel["models/release/stage1_combiner/c.pt"].sha256 == (
        preset.stage1.combiner_sha256
    )

    # promote_champion CLI rejects --onset_combiner_path with < 2 models (promote_champion.py:429)
    with pytest.raises(SystemExit) as exc_pc:
        promote_champion.main(
            [
                "--name",
                "bad_cli",
                "--onset_model_paths",
                str(s1_a),
                "--onset_combiner_path",
                str(comb),
                "--arrow_model_paths",
                str(s2_a),
                "--no-sync_models",
                "--no-publish_weights",
            ]
        )
    assert exc_pc.value.code == 2
    assert "--onset_combiner_path" in capsys.readouterr().err


def test_cli_validation_and_loader_forwarding_for_onset_combiner(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cover eval_cli_helpers:439, e2e_eval/cli:466, generator/cli:1057,1126, s1_cpu_sweep_cli:533."""
    # eval_cli_helpers.validate_cli_args rejects --onset_combiner_path with < 2 models
    parser = eval_cli.build_parser()
    args_bad_e2e = parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--onset_model_paths",
            "a.pt",
            "--onset_combiner_path",
            "c.pt",
            "--arrow_model_path",
            "s2.pt",
        ]
    )
    with pytest.raises(SystemExit) as exc_e2e:
        eval_cli_helpers.validate_cli_args(parser, args_bad_e2e)
    assert exc_e2e.value.code == 2

    # e2e_eval.cli._load_cli_models forwards onset_combiner_path (cli.py:466)
    s1_a = tmp_path / "a.pt"
    s1_b = tmp_path / "b.pt"
    s2_a = tmp_path / "s2.pt"
    comb = tmp_path / "c.pt"
    for p in (s1_a, s1_b, s2_a, comb):
        torch.save({}, p)
    args_ok = parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--onset_model_paths",
            str(s1_a),
            str(s1_b),
            "--onset_combiner_path",
            str(comb),
            "--arrow_model_path",
            str(s2_a),
        ]
    )
    with (
        mock.patch.object(
            stage1_inference,
            "load_onset_models_auto",
            return_value="s1-ens",
            autospec=True,
        ) as m_s1,
        mock.patch.object(
            generator,
            "load_arrow_model_auto",
            return_value="s2-mod",
            autospec=True,
        ),
    ):
        s1_m, _, s2_m, _, _ = e2e_cli._load_cli_models(  # noqa: SLF001
            args_ok,
            device=torch.device("cpu"),
            hmm_alpha=0.0,
            onset_paths=[str(s1_a), str(s1_b)],
            arrow_paths=[str(s2_a)],
        )
    assert s1_m == "s1-ens" and s2_m == "s2-mod"
    assert m_s1.call_args.kwargs["combiner_path"] == str(comb)

    # generator/cli.py rejects --onset_combiner_path with --onset_model_path (1057) or < 2 paths (1126)
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    out_sm = tmp_path / "out.sm"
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_g1:
        generator_cli.main(
            [
                "--audio_path",
                str(audio),
                "--output_file",
                str(out_sm),
                "--onset_model_path",
                str(s1_a),
                "--onset_combiner_path",
                str(comb),
                "--arrow_model_path",
                str(s2_a),
            ]
        )
    assert exc_g1.value.code == 2
    assert "--onset_combiner_path requires --onset_model_paths." in (
        capsys.readouterr().err
    )

    with pytest.raises(SystemExit) as exc_g2:
        generator_cli.main(
            [
                "--audio_path",
                str(audio),
                "--output_file",
                str(out_sm),
                "--onset_model_paths",
                str(s1_a),
                "--onset_combiner_path",
                str(comb),
                "--arrow_model_path",
                str(s2_a),
            ]
        )
    assert exc_g2.value.code == 2
    assert "with >= 2 models" in capsys.readouterr().err

    # s1_cpu_sweep_cli forwards combiner_path inside _load_model (s1_cpu_sweep_cli.py:533)
    out_json = tmp_path / "sweep_out.json"
    cache_dir = tmp_path / "sweep_cache"

    @dataclasses.dataclass
    class _DummyArm:
        name: str = "base"

    @dataclasses.dataclass
    class _DummyArmResult:
        arm: _DummyArm
        n_charts: int = 1

    def _invoke_loader(_groups, **kw):
        kw["load_onset_model_fn"]()
        return [], {"cache_hits": 0, "cache_misses": 1}

    arm_res = _DummyArmResult(arm=_DummyArm(), n_charts=1)
    with (
        mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            e2e_eval,
            "load_e2e_song_groups",
            return_value=[argparse.Namespace(song_key="s", charts=[])],
            autospec=True,
        ),
        mock.patch.object(
            s1_cpu_sweep_cli,
            "extract_or_load_raw_s1_songs",
            side_effect=_invoke_loader,
            autospec=True,
        ),
        mock.patch.object(
            s1_cpu_sweep,
            "sweep_s1_decode_arms_cpu",
            return_value=([arm_res], {"best": "base"}),
            autospec=True,
        ),
        mock.patch.object(
            s1_cpu_sweep,
            "format_sweep_table",
            return_value="table",
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "load_onset_models_auto",
            return_value="sweep-ens",
            autospec=True,
        ) as m_sweep_s1,
    ):
        rc = s1_cpu_sweep_cli.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--cache_dir",
                str(cache_dir),
                "--onset_model_paths",
                str(s1_a),
                str(s1_b),
                "--onset_combiner_path",
                str(comb),
                "--output",
                str(out_json),
                "--device",
                "cpu",
            ]
        )
    assert rc == 0
    assert m_sweep_s1.call_args.kwargs["combiner_path"] == str(comb)
    assert json.loads(out_json.read_text(encoding="utf-8"))["onset_combiner_path"] == (
        str(comb)
    )


def test_predict_itgpt_pack_from_audio_with_combiner_and_riff_boost(
    tmp_path: pathlib.Path,
) -> None:
    """Exercise predict_itgpt_pack_from_audio combiner path including riff probe and member cache."""

    class _DummyPackMember(torch.nn.Module):
        def __init__(self, fill_logit: float) -> None:
            super().__init__()
            self.fill_logit = float(fill_logit)
            self.n_frames_per_beat = 8
            self.max_beats = 64
            self.audio_feature_type = "mert"
            self.n_enc_layers = 1
            self.dummy_param = torch.nn.Parameter(torch.zeros(1))

        def forward_logits(self, mert: torch.Tensor, *_args, **_kwargs) -> torch.Tensor:
            b, t = int(mert.shape[0]), int(mert.shape[1])
            is_nz = (mert.abs().amax(dim=(2, 3)) > 0.0).to(mert.dtype)
            logits = torch.full(
                (b, t, 48), -10.0, device=mert.device, dtype=torch.float32
            )
            logits[:, :, 0] = -10.0 + is_nz * (self.fill_logit + 10.0)
            return logits

        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            return torch.sigmoid(self.forward_logits(inputs["audio"]))

    wav_path = tmp_path / "tone.wav"
    sil_wav_path = tmp_path / "silence.wav"
    sr = 22050
    t_ax = np.arange(sr * 4, dtype=np.float32) / sr
    pcm = (0.25 * np.sin(2.0 * np.pi * 440.0 * t_ax) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    with wave.open(str(sil_wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.zeros_like(pcm).tobytes())

    m0_p = tmp_path / "m0.pt"
    m1_p = tmp_path / "m1.pt"
    m0_p.write_bytes(b"m0")
    m1_p.write_bytes(b"m1")
    m_comb = s1_combiner.PowerMonotoneCombiner(2, 25, hidden=8, dropout=0.0).eval()
    with torch.no_grad():
        m_comb.out_bias.fill_(6.0)
    comb = s1_combiner.Stage1EnsembleCombiner(
        models=(m_comb,),
        n_members=2,
        include_nbr=True,
        include_b2=True,
        base_weights=(0.5, 0.5),
    )
    # Raw linear average (~0.15 < 0.45) emits 0 onsets without combiner,
    # whereas the +6.0-biased combiner lifts active audio above threshold
    # while still emitting strictly 0 onsets on silent audio.
    ens_linear = loaders.OnsetEnsembleModelWrapper(
        models=(_DummyPackMember(-2.0), _DummyPackMember(-1.5)),
        weights=(0.5, 0.5),
        checkpoint_paths=(str(m0_p), str(m1_p)),
    )
    ens = loaders.OnsetEnsembleModelWrapper(
        models=(_DummyPackMember(-2.0), _DummyPackMember(-1.5)),
        weights=(0.5, 0.5),
        checkpoint_paths=(str(m0_p), str(m1_p)),
        combiner=comb,
    )
    grid = beat_grid_mod.BeatGrid(
        beat_times=np.arange(8, dtype=np.float64) * 0.5,
        downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
        bpm=120.0,
        tracker="synthetic",
    )
    diff_presets = (
        loaders.DifficultyPreset(
            name="Easy",
            meter=4,
            target_density=0.5,
            allowed_slots=loaders.SLOTS_16TH_24TH,
        ),
        loaders.DifficultyPreset(
            name="Challenge",
            meter=10,
            target_density=2.0,
            allowed_slots=loaders.SLOTS_16TH_24TH,
        ),
    )

    def _fake_prepare_ssl(audio_path, *_args, **_kwargs):
        is_sil = pathlib.Path(audio_path).name == "silence.wav"
        arr = (
            np.zeros((8, 8, 16), dtype=np.float32)
            if is_sil
            else np.ones((8, 8, 16), dtype=np.float32)
        )
        return arr, {8: arr}, {}

    lin_grids: dict[str, np.ndarray] = {}
    cold_grids: dict[str, np.ndarray] = {}
    warm_grids: dict[str, np.ndarray] = {}
    sil_lin_grids: dict[str, np.ndarray] = {}
    sil_grids: dict[str, np.ndarray] = {}
    cache_dir = tmp_path / "s1_members"
    with (
        mock.patch.object(
            stage1_inference,
            "prepare_beat_ssl_for_onset_model",
            side_effect=_fake_prepare_ssl,
            autospec=True,
        ) as m_ssl,
        member_cache.member_cache_scope(cache_dir) as scope,
    ):
        # Run combiner cold FIRST so member cache genuinely exercises miss + write.
        onsets_cold, _ = stage1_inference.predict_itgpt_pack_from_audio(
            str(wav_path),
            ens,
            difficulties=diff_presets,
            beat_grid=grid,
            threshold=0.45,
            device="cpu",
            s1_intro_preroll_beats=0,
            s1_density_clamp_band=0.0,
            s1_riff_boost=0.25,
            filter_silence=False,
            out_slot_prob_grids=cold_grids,
        )
        assert scope.misses == 2 and scope.hits == 0
        ssl_calls_after_cold = m_ssl.call_count
        onsets_warm, _ = stage1_inference.predict_itgpt_pack_from_audio(
            str(wav_path),
            ens,
            difficulties=diff_presets,
            beat_grid=grid,
            threshold=0.45,
            device="cpu",
            s1_intro_preroll_beats=0,
            s1_density_clamp_band=0.0,
            s1_riff_boost=0.25,
            filter_silence=False,
            out_slot_prob_grids=warm_grids,
        )
        assert scope.misses == 2 and scope.hits == 2
        assert m_ssl.call_count == ssl_calls_after_cold
        _, _ = stage1_inference.predict_itgpt_pack_from_audio(
            str(wav_path),
            ens_linear,
            difficulties=diff_presets,
            beat_grid=grid,
            threshold=0.45,
            device="cpu",
            s1_intro_preroll_beats=0,
            s1_density_clamp_band=0.0,
            s1_riff_boost=0.25,
            filter_silence=False,
            out_slot_prob_grids=lin_grids,
        )
        _, _ = stage1_inference.predict_itgpt_pack_from_audio(
            str(sil_wav_path),
            ens_linear,
            difficulties=diff_presets,
            beat_grid=grid,
            threshold=0.45,
            device="cpu",
            s1_intro_preroll_beats=0,
            s1_density_clamp_band=0.0,
            s1_riff_boost=0.25,
            filter_silence=False,
            out_slot_prob_grids=sil_lin_grids,
        )
        _, _ = stage1_inference.predict_itgpt_pack_from_audio(
            str(sil_wav_path),
            ens,
            difficulties=diff_presets,
            beat_grid=grid,
            threshold=0.45,
            device="cpu",
            s1_intro_preroll_beats=0,
            s1_density_clamp_band=0.0,
            s1_riff_boost=0.25,
            filter_silence=False,
            out_slot_prob_grids=sil_grids,
        )
    assert set(onsets_cold.keys()) == {"Easy", "Challenge"}
    assert float(lin_grids["Easy"][:, 0].max()) < 0.20
    assert float(lin_grids["Challenge"][:, 0].max()) < 0.20
    assert float(cold_grids["Easy"][:, 0].min()) > 0.85
    assert float(cold_grids["Challenge"][:, 0].min()) > 0.85
    assert onsets_cold["Easy"].size == 8 and onsets_cold["Challenge"].size == 8
    np.testing.assert_allclose(onsets_cold["Easy"], onsets_warm["Easy"])
    np.testing.assert_allclose(onsets_cold["Challenge"], onsets_warm["Challenge"])
    np.testing.assert_allclose(cold_grids["Easy"], warm_grids["Easy"])
    np.testing.assert_allclose(cold_grids["Challenge"], warm_grids["Challenge"])
    assert float(sil_grids["Easy"].max()) < 0.001
    assert float(sil_grids["Challenge"].max()) < 0.001
    np.testing.assert_allclose(sil_grids["Easy"], sil_lin_grids["Easy"], atol=1e-6)
    np.testing.assert_allclose(
        sil_grids["Challenge"], sil_lin_grids["Challenge"], atol=1e-6
    )


def test_combiner_ctx_dim_and_checkpoint_schema_validation(
    tmp_path: pathlib.Path,
) -> None:
    """Validate expected_combiner_ctx_dim and save/load malformed-checkpoint errors."""
    assert (
        s1_combiner.expected_combiner_ctx_dim(include_nbr=False, include_b2=False) == 11
    )
    assert (
        s1_combiner.expected_combiner_ctx_dim(include_nbr=True, include_b2=False) == 21
    )
    assert (
        s1_combiner.expected_combiner_ctx_dim(include_nbr=True, include_b2=True) == 25
    )
    with pytest.raises(ValueError, match="include_b2=True requires include_nbr=True"):
        s1_combiner.expected_combiner_ctx_dim(include_nbr=False, include_b2=True)

    dummy_m = s1_combiner.PowerMonotoneCombiner(2, 25, hidden=0, dropout=0.0)
    with pytest.raises(ValueError, match="does not match expected 25"):
        s1_combiner.save_stage1_combiner(
            tmp_path / "bad_ctx_save.pt",
            fold_states=[dummy_m.state_dict()],
            n_members=2,
            ctx_dim=11,
            hidden=0,
            dropout=0.0,
            include_nbr=True,
            include_b2=True,
            base_weights=[0.5, 0.5],
        )

    missing_keys_p = tmp_path / "missing_keys.pt"
    torch.save({"format": s1_combiner.CHECKPOINT_FORMAT}, missing_keys_p)
    with pytest.raises(ValueError, match="missing n_members or ctx_dim"):
        s1_combiner.load_stage1_combiner(missing_keys_p, device="cpu")

    bad_ctx_load_p = tmp_path / "bad_ctx_load.pt"
    torch.save(
        {
            "format": s1_combiner.CHECKPOINT_FORMAT,
            "n_members": 2,
            "ctx_dim": 11,
            "hidden": 0,
            "dropout": 0.0,
            "include_nbr": True,
            "include_b2": True,
            "base_weights": [0.5, 0.5],
            "fold_states": [dummy_m.state_dict()],
        },
        bad_ctx_load_p,
    )
    with pytest.raises(ValueError, match="expected 25"):
        s1_combiner.load_stage1_combiner(bad_ctx_load_p, device="cpu")

    non_dict_fold_p = tmp_path / "non_dict_fold.pt"
    torch.save(
        {
            "format": s1_combiner.CHECKPOINT_FORMAT,
            "n_members": 2,
            "ctx_dim": 25,
            "hidden": 0,
            "dropout": 0.0,
            "include_nbr": True,
            "include_b2": True,
            "base_weights": [0.5, 0.5],
            "fold_states": ["not-a-state-dict"],
        },
        non_dict_fold_p,
    )
    with pytest.raises(ValueError, match="non-dict fold_states"):
        s1_combiner.load_stage1_combiner(non_dict_fold_p, device="cpu")


def test_predict_itgpt_onsets_for_mert_with_combiner_and_silence_zero_fp() -> None:
    """Unmocked ensemble predict_itgpt_onsets_for_mert uses combiner and emits 0 silence FPs."""

    class _DummyMember(torch.nn.Module):
        def __init__(self, fill_logit: float) -> None:
            super().__init__()
            self.fill_logit = float(fill_logit)
            self.n_frames_per_beat = 8
            self.max_beats = 64
            self.audio_feature_type = "mert"
            self.n_enc_layers = 1
            self.dummy_param = torch.nn.Parameter(torch.zeros(1))

        def forward_logits(self, mert: torch.Tensor, *_args, **_kwargs) -> torch.Tensor:
            b, t = int(mert.shape[0]), int(mert.shape[1])
            is_nz = (mert.abs().amax(dim=(2, 3)) > 0.0).to(mert.dtype)
            logits = torch.full(
                (b, t, 48), -10.0, device=mert.device, dtype=torch.float32
            )
            logits[:, :, 0] = -10.0 + is_nz * (self.fill_logit + 10.0)
            return logits

        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            return torch.sigmoid(self.forward_logits(inputs["audio"]))

    m0 = _DummyMember(-2.0)
    m1 = _DummyMember(-1.5)
    m_comb = s1_combiner.PowerMonotoneCombiner(2, 25, hidden=8, dropout=0.0).eval()
    with torch.no_grad():
        m_comb.out_bias.fill_(6.0)
    comb = s1_combiner.Stage1EnsembleCombiner(
        models=(m_comb,),
        n_members=2,
        include_nbr=True,
        include_b2=True,
        base_weights=(0.5, 0.5),
    )
    ens_linear = loaders.OnsetEnsembleModelWrapper(
        models=(m0, m1),
        weights=(0.5, 0.5),
    )
    ens = loaders.OnsetEnsembleModelWrapper(
        models=(m0, m1),
        weights=(0.5, 0.5),
        combiner=comb,
    )
    grid = beat_grid_mod.BeatGrid(
        beat_times=np.arange(8, dtype=np.float64) * 0.5,
        downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
        bpm=120.0,
        tracker="synthetic",
    )

    # Zero-audio MERT -> strictly 0 onsets even with +6.0 combiner bias!
    zero_mert = np.zeros((8, 8, 16), dtype=np.float32)
    sil_onsets = predict_mert.predict_itgpt_onsets_for_mert(
        "silence_test",
        zero_mert,
        grid,
        ens,
        difficulty="challenge",
        target_density=2.0,
        meter=10,
        threshold=0.45,
        max_beats=64,
        device=torch.device("cpu"),
        align_downbeat=False,
        s1_intro_preroll_beats=0,
    )
    assert sil_onsets.size == 0

    # Non-zero MERT: linear average (~0.15 < 0.45) emits 0 onsets, while combiner lifts slot 0 > 0.85
    nz_mert = np.ones((8, 8, 16), dtype=np.float32)
    lin_slot_probs: dict[str, np.ndarray] = {}
    lin_onsets = predict_mert.predict_itgpt_onsets_for_mert(
        "active_linear",
        nz_mert,
        grid,
        ens_linear,
        difficulty="challenge",
        target_density=2.0,
        meter=10,
        threshold=0.45,
        max_beats=64,
        device=torch.device("cpu"),
        align_downbeat=False,
        s1_intro_preroll_beats=0,
        out_slot_probs=lin_slot_probs,
    )
    assert lin_onsets.size == 0
    assert lin_slot_probs["slot_probs"].size == 0

    out_slot_probs: dict[str, np.ndarray] = {}
    onsets = predict_mert.predict_itgpt_onsets_for_mert(
        "active_test",
        nz_mert,
        grid,
        ens,
        difficulty="challenge",
        target_density=2.0,
        meter=10,
        threshold=0.45,
        max_beats=64,
        device=torch.device("cpu"),
        align_downbeat=False,
        s1_intro_preroll_beats=0,
        out_slot_probs=out_slot_probs,
    )
    assert onsets.size == 8
    assert out_slot_probs["slot_probs"].shape == (8,)
    assert float(out_slot_probs["slot_probs"].min()) > 0.85

    # Riff-boost probe branch in predict_itgpt_onsets_for_mert with combiner
    onsets_riff = predict_mert.predict_itgpt_onsets_for_mert(
        "active_riff",
        nz_mert,
        grid,
        ens,
        difficulty="hard",
        target_density=1.2,
        meter=8,
        threshold=0.45,
        max_beats=64,
        device=torch.device("cpu"),
        align_downbeat=False,
        s1_intro_preroll_beats=0,
        s1_riff_boost=0.25,
    )
    assert onsets_riff.size == 8

    # Verify set_onset_model_device traverses combiner cleanly
    stage2_packing.set_onset_model_device(ens, "cpu")
    assert comb.device == torch.device("cpu")
