import json
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest

from stepcovnet import beat_tracking, e2e_eval, generator
from stepcovnet.e2e_eval import cli as eval_e2e_charts
from stepcovnet.stage1 import inference as stage1_inference
from tests import e2e_eval_test


def test_eval_e2e_charts_cli_validation() -> None:
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--onset_model_path",
                "a.pt",
                "--onset_model_paths",
                "b.pt",
                "c.pt",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--onset_weights",
                "0.5",
                "0.5",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--onset_hold_weights",
                "0.5",
                "0.5",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--onset_model_paths",
                "a.pt",
                "b.pt",
                "--onset_hold_weights",
                "0.5",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--onset_model_paths",
                "a.pt",
                "b.pt",
                "--onset_hold_weights",
                "-0.1",
                "1.0",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--arrow_model_path",
                "a.pt",
                "--arrow_model_paths",
                "b.pt",
                "c.pt",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--arrow_meta_stacker_path",
                "meta.pt",
            ]
        )


def test_eval_e2e_charts_cli_post_defaults() -> None:
    parsed = eval_e2e_charts._build_parser().parse_args(
        ["--training_index_paths", "dummy.json"]
    )
    assert parsed.selection_hold_bias == 0.0
    assert parsed.selection_crossover_penalty == 0.0
    assert parsed.selection_crossover_deadband == 0.0
    assert parsed.selection_rate_control_bands == "v4"
    assert parsed.selection_s1_hold_rate_control == pytest.approx(0.0)
    assert parsed.selection_s1_hold_rc_gate == pytest.approx(0.0)
    assert parsed.selection_s1_hold_prior_per_diff is False
    assert parsed.selection_s1_hold_prior_jump_guard == "none"
    assert parsed.selection_s1_slot_prob_gate == pytest.approx(0.0)
    assert parsed.subslot_offset_scale == pytest.approx(0.0)

    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--selection_s1_hold_prior_jump_guard",
                "bad_guard",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            ["--training_index_paths", "dummy.json", "--subslot_offset_scale", "-0.5"]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--selection_s1_hold_rate_control",
                "1.5",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--selection_s1_hold_rc_gate",
                "-0.1",
            ]
        )

    fp_zero = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        subslot_offset_scale=0.0,
    )
    fp_one = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        subslot_offset_scale=1.0,
    )
    assert fp_zero != fp_one
    assert parsed.s1_bar_phase_tta is False
    assert parsed.s1_beat_vocab_blend_weight == pytest.approx(0.0)
    assert parsed.s1_beat_hmm_alpha == pytest.approx(0.0)
    assert parsed.s1_density_clamp_band == pytest.approx(0.0)
    assert parsed.s1_density_clamp_max_shift == pytest.approx(0.8)
    assert parsed.s1_gap4_nms_prob_cap == pytest.approx(0.0)
    assert parsed.s1_quiet_rel_db is None
    assert parsed.s1_quiet_window_sec == pytest.approx(0.25)
    fp_bar = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_bar_phase_tta=True,
    )
    fp_vocab = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_beat_vocab_blend_weight=0.25,
    )
    fp_hmm = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_beat_hmm_alpha=0.2,
    )
    fp_clamp = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_density_clamp_band=0.04,
    )
    fp_gap4 = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_gap4_nms_prob_cap=0.75,
    )
    fp_quiet = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_quiet_rel_db=-18.0,
        s1_quiet_window_sec=0.25,
    )
    fp_zero_hw_none = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt"],
        onset_weights=None,
        onset_hold_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        subslot_offset_scale=0.0,
    )
    assert fp_zero_hw_none == fp_zero
    fp_hw_set = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt", "n.pt"],
        onset_weights=[0.7, 0.3],
        onset_hold_weights=[0.2, 0.8],
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
    )
    fp_hw_unset = eval_e2e_charts._compute_onset_fingerprint(
        onset_paths=["m.pt", "n.pt"],
        onset_weights=[0.7, 0.3],
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
    )
    assert fp_hw_set != fp_hw_unset
    assert len({fp_zero, fp_bar, fp_vocab, fp_hmm, fp_clamp, fp_gap4, fp_quiet}) == 7
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            ["--training_index_paths", "dummy.json", "--s1_quiet_rel_db", "1.0"]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            ["--training_index_paths", "dummy.json", "--s1_quiet_window_sec", "-0.1"]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--s1_density_clamp_band",
                "-0.01",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--s1_gap4_nms_prob_cap",
                "1.5",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--s1_beat_vocab_blend_weight",
                "-0.1",
            ]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            ["--training_index_paths", "dummy.json", "--s1_beat_hmm_alpha", "1.5"]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--selection_crossover_deadband",
                "-0.1",
            ]
        )
    parsed_signed = eval_e2e_charts._build_parser().parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--selection_crossover_penalty",
            "-0.75",
            "--selection_crossover_deadband",
            "1.25",
            "--selection_motif_alpha",
            "0.75",
        ]
    )
    assert parsed_signed.selection_crossover_penalty == pytest.approx(-0.75)
    assert parsed_signed.selection_crossover_deadband == pytest.approx(1.25)
    assert parsed_signed.selection_motif_alpha == pytest.approx(0.75)
    from stepcovnet.e2e_eval import superbatch_sweep, types  # noqa: PLC0415

    ovr = superbatch_sweep.cand_decoding_overrides(
        types.E2eDecodingConfig(selection_motif_alpha=1.25)
    )
    assert ovr["motif_prior_alpha"] == pytest.approx(1.25)
    for band_preset in ("cp0", "cp0_hihold", "cp0_hihold2"):
        parsed_band = eval_e2e_charts._build_parser().parse_args(
            [
                "--training_index_paths",
                "dummy.json",
                "--selection_rate_control_bands",
                band_preset,
            ]
        )
        assert parsed_band.selection_rate_control_bands == band_preset
    assert parsed.selection_hold_lookahead == 0
    assert parsed.selection_mbr_beam == 4
    assert parsed.selection_mbr_mode == "mbr"
    assert parsed.selection_hold_lookahead_margin == pytest.approx(0.0)
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            ["--training_index_paths", "dummy.json", "--selection_hold_lookahead", "-1"]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            ["--training_index_paths", "dummy.json", "--selection_mbr_beam", "0"]
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--selection_hold_lookahead_margin",
                "nan",
            ]
        )


def test_eval_e2e_charts_cli_slot_prob_gate_plumbing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx_path = e2e_eval_test._write_temp_manifest(
            root,
            manifest_name="training_index.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        )
                    ],
                )
            ],
        )
        onset_ckpt = root / "s1.pt"
        onset_ckpt.write_bytes(b"s1")
        arrow_ckpt = root / "s2.pt"
        arrow_ckpt.write_bytes(b"s2")
        fake_grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        arrow_wrapper = e2e_eval_test._tiny_arrow_wrapper()
        captured_kw: dict[str, object] = {}

        def _fake_pack_from_audio(
            *_args: object, **kwargs: object
        ) -> tuple[dict, object]:
            out_sp = kwargs.get("out_slot_probs")
            if isinstance(out_sp, dict):
                for p in kwargs["difficulties"]:  # type: ignore[index]
                    out_sp[p.name] = np.array(
                        [0.92, 0.65, 0.90, 0.88], dtype=np.float32
                    )
            return (
                {"challenge:10:0": np.array([0.5, 1.0, 1.5, 2.0])},
                fake_grid,
            )

        def _fake_decode_pack(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            *_args: object,
            **kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            captured_kw.update(kwargs)
            return [
                (
                    np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
                    np.array([64, 16, 4, 1], dtype=np.int64),
                )
                for _ in chart_specs
            ]

        with (
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                eval_e2e_charts.generator,
                "load_arrow_model_auto",
                return_value=arrow_wrapper,
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ) as mock_est,
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack_from_audio,
                autospec=True,
            ) as mock_pack,
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_onsets_for_mert",
                return_value=np.zeros((0,), dtype=np.float64),
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "needs_spectral48_transient",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_decode_pack,
                autospec=True,
            ),
        ):
            rc = eval_e2e_charts.main(
                [
                    "--training_index_paths",
                    str(idx_path),
                    "--onset_model_path",
                    str(onset_ckpt),
                    "--arrow_model_path",
                    str(arrow_ckpt),
                    "--modes",
                    "e2e",
                    "--cache_dir",
                    str(root / "cache"),
                    "--selection_s1_slot_prob_gate",
                    "0.78",
                    "--selection_s1_hold_prior_per_diff",
                    "--selection_s1_hold_prior_jump_guard",
                    "preserve_jump_odds",
                    "--selection_rate_control_bands",
                    "cp0",
                    "--selection_s1_hold_rate_control",
                    "0.75",
                    "--selection_s1_hold_rc_gate",
                    "0.05",
                    "--device",
                    "cpu",
                ]
            )
            assert rc == 0
        assert captured_kw["selection_rate_control_bands"] == "cp0"
        assert float(captured_kw["selection_s1_hold_rate_control"]) == pytest.approx(
            0.75
        )
        assert float(captured_kw["selection_s1_hold_rc_gate"]) == pytest.approx(0.05)
        assert captured_kw["selection_s1_hold_prior_per_diff"] is True
        assert captured_kw["selection_s1_hold_prior_jump_guard"] == "preserve_jump_odds"
        assert float(captured_kw["selection_s1_slot_prob_gate"]) == pytest.approx(0.78)
        assert "s1_slot_probs" in captured_kw
        assert mock_est.call_count == 1
        assert mock_pack.call_count == 1


def test_eval_e2e_charts_main_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx_path = e2e_eval_test._write_temp_manifest(
            root,
            manifest_name="training_index.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        )
                    ],
                )
            ],
        )
        onset_ckpt = root / "s1.pt"
        onset_ckpt.write_bytes(b"s1")
        arrow_ckpt = root / "s2.pt"
        arrow_ckpt.write_bytes(b"s2")
        out_json = root / "out" / "eval_e2e.json"

        fake_grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        arrow_wrapper = e2e_eval_test._tiny_arrow_wrapper()

        def _fake_decode_pack(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            *_args: object,
            **_kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            return [
                (
                    np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
                    np.array([64, 16, 4, 1], dtype=np.int64),
                )
                for _ in chart_specs
            ]

        with (
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                eval_e2e_charts.generator,
                "load_arrow_model_auto",
                return_value=arrow_wrapper,
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                return_value=(
                    {"challenge:10:0": np.array([0.5, 1.0, 1.5, 2.0])},
                    fake_grid,
                ),
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_onsets_for_mert",
                return_value=np.zeros((0,), dtype=np.float64),
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "needs_spectral48_transient",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_decode_pack,
                autospec=True,
            ),
        ):
            rc = eval_e2e_charts.main(
                [
                    "--training_index_paths",
                    str(idx_path),
                    "--onset_model_path",
                    str(onset_ckpt),
                    "--arrow_model_path",
                    str(arrow_ckpt),
                    "--modes",
                    "e2e",
                    "--seeds",
                    "42",
                    "123",
                    "--check_silence_fp",
                    "--cache_dir",
                    str(root / "cache"),
                    "--device",
                    "cpu",
                    "--output",
                    str(out_json),
                ]
            )
            assert rc == 0

            sweep_cfg = root / "sweep.json"
            sweep_cfg.write_text(
                json.dumps(
                    [{"selection_temperature": 0.8}, {"selection_temperature": 1.1}]
                ),
                encoding="utf-8",
            )
            sweep_out = root / "sweep_out" / "summary.json"
            rc_sweep = eval_e2e_charts.main(
                [
                    "--training_index_paths",
                    str(idx_path),
                    "--onset_model_path",
                    str(onset_ckpt),
                    "--arrow_model_path",
                    str(arrow_ckpt),
                    "--modes",
                    "e2e",
                    "--sweep_config",
                    str(sweep_cfg),
                    "--device",
                    "cpu",
                    "--output",
                    str(sweep_out),
                ]
            )
            assert rc_sweep == 0
            assert sweep_out.is_file()

        assert out_json.is_file()
        report = json.loads(out_json.read_text(encoding="utf-8"))
        assert report["schema_version"] == e2e_eval.SCHEMA_VERSION
        assert report["run_name"] == "out"
        assert report["modes"]["e2e"]["ev_f1_20ms"] == pytest.approx(1.0)
        assert report["modes"]["e2e"]["n_seeds"] == 2
        assert report["silence_grounding"]["passed"] is True
        stdout = capsys.readouterr().out
        assert "E2E Eval" in stdout
        assert "Perf (" in stdout
        assert "Silence grounding" in stdout


def test_default_inductor_cache_dir_prefers_native_linux_cache() -> None:
    """Native Linux home cache is preferred over slow /mnt/c mounts when available."""
    with mock.patch.object(eval_e2e_charts.os, "name", "posix"):
        with mock.patch.dict(
            eval_e2e_charts.os.environ, {"XDG_CACHE_HOME": "/home/tester/.cache"}
        ):
            assert eval_e2e_charts._default_inductor_cache_dir() == (
                "/home/tester/.cache/stepcovnet/torchinductor_cache"
            )
        with mock.patch.dict(
            eval_e2e_charts.os.environ, {"XDG_CACHE_HOME": "/mnt/c/Users/x/.cache"}
        ):
            assert eval_e2e_charts._default_inductor_cache_dir().endswith(
                "_tmp/torchinductor_cache"
            )


def test_eval_e2e_charts_forwards_s1_bar_phase_and_blend_flags() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx_path = e2e_eval_test._write_temp_manifest(
            root,
            manifest_name="training_index.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        )
                    ],
                )
            ],
        )
        onset_ckpt = root / "s1.pt"
        onset_ckpt.write_bytes(b"s1")
        arrow_ckpt = root / "s2.pt"
        arrow_ckpt.write_bytes(b"s2")
        fake_grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        arrow_wrapper = e2e_eval_test._tiny_arrow_wrapper()
        captured_pack_kw: list[dict[str, object]] = []

        def _fake_pack_from_audio(
            _audio_path: str,
            _onset_model: object,
            *,
            difficulties: list[stage1_inference.DifficultyPreset],
            **_kwargs: object,
        ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
            captured_pack_kw.append(dict(_kwargs))
            return {
                p.name: np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
                for p in difficulties
            }, fake_grid

        with (
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                eval_e2e_charts.generator,
                "load_arrow_model_auto",
                return_value=arrow_wrapper,
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack_from_audio,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_onsets_for_mert",
                return_value=np.zeros((0,), dtype=np.float64),
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "needs_spectral48_transient",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                return_value=[
                    (
                        np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
                        np.array([64, 16, 4, 1], dtype=np.int64),
                    )
                ],
                autospec=True,
            ),
        ):
            rc = eval_e2e_charts.main(
                [
                    "--training_index_paths",
                    str(idx_path),
                    "--onset_model_path",
                    str(onset_ckpt),
                    "--arrow_model_path",
                    str(arrow_ckpt),
                    "--modes",
                    "e2e",
                    "--s1_bar_phase_tta",
                    "--s1_beat_vocab_blend_weight",
                    "0.25",
                    "--s1_beat_hmm_alpha",
                    "0.15",
                    "--s1_density_clamp_band",
                    "0.04",
                    "--s1_density_clamp_max_shift",
                    "0.9",
                    "--s1_gap4_nms_prob_cap",
                    "0.75",
                    "--s1_quiet_rel_db",
                    "-18.0",
                    "--s1_quiet_window_sec",
                    "0.3",
                    "--device",
                    "cpu",
                ]
            )
            assert rc == 0
        assert captured_pack_kw[0]["s1_bar_phase_tta"] is True
        assert captured_pack_kw[0]["s1_beat_vocab_blend_weight"] == pytest.approx(0.25)
        assert captured_pack_kw[0]["s1_beat_hmm_alpha"] == pytest.approx(0.15)
        assert captured_pack_kw[0]["s1_density_clamp_band"] == pytest.approx(0.04)
        assert captured_pack_kw[0]["s1_density_clamp_max_shift"] == pytest.approx(0.9)
        assert captured_pack_kw[0]["s1_gap4_nms_prob_cap"] == pytest.approx(0.75)
        assert captured_pack_kw[0]["s1_quiet_rel_db"] == pytest.approx(-18.0)
        assert captured_pack_kw[0]["s1_quiet_window_sec"] == pytest.approx(0.3)


def test_eval_e2e_charts_forwards_onset_hold_weights() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx_path = e2e_eval_test._write_temp_manifest(
            root,
            manifest_name="training_index.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        )
                    ],
                )
            ],
        )
        s1_a = root / "s1_a.pt"
        s1_b = root / "s1_b.pt"
        s1_a.write_bytes(b"s1a")
        s1_b.write_bytes(b"s1b")
        arrow_ckpt = root / "s2.pt"
        arrow_ckpt.write_bytes(b"s2")
        out_json = root / "out" / "eval_e2e.json"
        fake_grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        arrow_wrapper = e2e_eval_test._tiny_arrow_wrapper()
        ens_obj = stage1_inference.OnsetEnsembleModelWrapper(
            models=(object(), object()),
            weights=(0.7, 0.3),
            hold_weights=(0.2, 0.8),
        )
        with (
            mock.patch.object(
                stage1_inference,
                "load_onset_models_auto",
                return_value=ens_obj,
                autospec=True,
            ) as mock_load_ens,
            mock.patch.object(
                eval_e2e_charts.generator,
                "load_arrow_model_auto",
                return_value=arrow_wrapper,
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                return_value=(
                    {"challenge:10:0": np.array([0.5, 1.0, 1.5, 2.0])},
                    fake_grid,
                ),
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                return_value=[
                    (
                        np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
                        np.array([64, 16, 4, 1], dtype=np.int64),
                    )
                ],
                autospec=True,
            ),
        ):
            rc = eval_e2e_charts.main(
                [
                    "--training_index_paths",
                    str(idx_path),
                    "--onset_model_paths",
                    str(s1_a),
                    str(s1_b),
                    "--onset_weights",
                    "0.7",
                    "0.3",
                    "--onset_hold_weights",
                    "0.2",
                    "0.8",
                    "--arrow_model_path",
                    str(arrow_ckpt),
                    "--modes",
                    "e2e",
                    "--device",
                    "cpu",
                    "--output",
                    str(out_json),
                ]
            )
            assert rc == 0
        mock_load_ens.assert_called_once()
        assert mock_load_ens.call_args.kwargs["weights"] == pytest.approx([0.7, 0.3])
        assert mock_load_ens.call_args.kwargs["hold_weights"] == pytest.approx(
            [0.2, 0.8]
        )
        report = json.loads(out_json.read_text(encoding="utf-8"))
        assert report["metadata"]["onset_hold_weights"] == pytest.approx([0.2, 0.8])


def test_eval_e2e_cli_s1_hold_end_flags_and_roundtrip() -> None:
    parser = eval_e2e_charts._build_parser()
    defaults = parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--onset_model_path",
            "s1.pt",
            "--arrow_model_path",
            "s2.pt",
        ]
    )
    assert defaults.s1_hold_end_alpha == pytest.approx(0.0)
    assert defaults.s1_hold_end_center == pytest.approx(0.68)

    with pytest.raises(SystemExit):
        eval_e2e_charts._validate_cli_args(
            parser,
            parser.parse_args(
                [
                    "--training_index_paths",
                    "dummy.json",
                    "--onset_model_path",
                    "s1.pt",
                    "--arrow_model_path",
                    "s2.pt",
                    "--s1_hold_end_alpha",
                    "-0.5",
                ]
            ),
        )
    with pytest.raises(SystemExit):
        eval_e2e_charts._validate_cli_args(
            parser,
            parser.parse_args(
                [
                    "--training_index_paths",
                    "dummy.json",
                    "--onset_model_path",
                    "s1.pt",
                    "--arrow_model_path",
                    "s2.pt",
                    "--s1_hold_end_center",
                    "1.2",
                ]
            ),
        )

    captured_kw: dict[str, object] = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx_path = e2e_eval_test._write_temp_manifest(
            root,
            manifest_name="training_index.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        )
                    ],
                )
            ],
        )
        onset_ckpt = root / "s1.pt"
        onset_ckpt.write_bytes(b"s1")
        arrow_ckpt = root / "s2.pt"
        arrow_ckpt.write_bytes(b"s2")
        fake_grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        arrow_wrapper = e2e_eval_test._tiny_arrow_wrapper()

        def _fake_pack(*_a: object, **kw: object) -> tuple[dict, object]:
            if isinstance(kw.get("out_hold_end_probs"), dict):
                kw["out_hold_end_probs"]["challenge:10:0"] = np.array(
                    [0.8, 0.9, 0.4, 0.7], dtype=np.float32
                )
            return {"challenge:10:0": np.array([0.5, 1.0, 1.5, 2.0])}, fake_grid

        def _fake_decode(
            *_a: object, **kw: object
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            captured_kw.update(kw)
            return [
                (
                    np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
                    np.array([64, 16, 4, 1], dtype=np.int64),
                )
            ]

        with (
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_end_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                eval_e2e_charts.generator,
                "load_arrow_model_auto",
                return_value=arrow_wrapper,
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_decode,
                autospec=True,
            ),
        ):
            rc = eval_e2e_charts.main(
                [
                    "--training_index_paths",
                    str(idx_path),
                    "--onset_model_path",
                    str(onset_ckpt),
                    "--arrow_model_path",
                    str(arrow_ckpt),
                    "--modes",
                    "e2e",
                    "--s1_hold_end_alpha",
                    "1.5",
                    "--s1_hold_end_center",
                    "0.72",
                    "--device",
                    "cpu",
                ]
            )
            assert rc == 0
        assert float(captured_kw["s1_hold_end_alpha"]) == pytest.approx(1.5)
        assert float(captured_kw["s1_hold_end_center"]) == pytest.approx(0.72)
        assert "s1_hold_end_probs" in captured_kw
        np.testing.assert_allclose(
            captured_kw["s1_hold_end_probs"][0],
            np.array([0.8, 0.9, 0.4, 0.7], dtype=np.float32),
        )
