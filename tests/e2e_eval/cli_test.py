import json
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest

from stepcovnet import beat_tracking, e2e_eval, generator
from stepcovnet.e2e_eval import cli as eval_e2e_charts
from stepcovnet.stage1 import inference as stage1_inference
from tests.e2e_eval import _e2e_eval_helpers as e2e_eval_test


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
    assert parsed.selection_kind_planner_keep_s1_priors is False
    assert parsed.subslot_offset_scale == pytest.approx(0.0)

    parsed_keep = eval_e2e_charts._build_parser().parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--selection_kind_planner_keep_s1_priors",
        ]
    )
    assert parsed_keep.selection_kind_planner_keep_s1_priors is True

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
    from stepcovnet.e2e_eval import types  # noqa: PLC0415
    from stepcovnet.e2e_eval.sweeps import superbatch_sweep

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
                    "--s1_intro_preroll_beats",
                    "16",
                    "--s1_intro_threshold",
                    "0.7",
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
        assert captured_pack_kw[0]["s1_intro_preroll_beats"] == 16
        assert captured_pack_kw[0]["s1_intro_threshold"] == pytest.approx(0.7)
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


def test_cli_remaining_branches(capsys: pytest.CaptureFixture[str]) -> None:
    from stepcovnet.e2e_eval import cli, stage1_cache, watchdog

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

        # Auto cache dir log print when resolved non-None.
        with mock.patch.object(
            cli,
            "resolve_cli_cache_dir",
            return_value=str(root / "auto_c"),
            autospec=True,
        ):
            assert cli._resolve_and_log_cli_cache_dir("auto", [str(idx_path)]) == str(
                root / "auto_c"
            )
        assert "Auto-using Stage-1 cache" in capsys.readouterr().out

        # Non-posix default_inductor_cache_dir fallback.
        fake_root = pathlib.Path(tmp)

        class _FakePath:
            def __init__(self, _p: str) -> None:
                self._p = fake_root / "src" / "stepcovnet" / "e2e_eval" / "cli.py"

            def resolve(self) -> pathlib.Path:
                return self._p

        with (
            mock.patch.object(cli.os, "name", "nt"),
            mock.patch.object(cli.pathlib, "Path", _FakePath),
        ):
            assert cli.default_inductor_cache_dir().endswith("torchinductor_cache")

        # Empty song_groups raises ValueError.
        with (
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                cli.generator,
                "load_arrow_model_auto",
                return_value=e2e_eval_test._tiny_arrow_wrapper(),
                autospec=True,
            ),
            mock.patch.object(
                cli.e2e_eval, "load_e2e_song_groups", return_value=[], autospec=True
            ),
            pytest.raises(ValueError, match="No valid songs"),
        ):
            cli.main(
                [
                    "--training_index_paths",
                    str(idx_path),
                    "--onset_model_path",
                    str(onset_ckpt),
                    "--arrow_model_path",
                    str(arrow_ckpt),
                ]
            )

        # Weight int8 packing for both single wrapper and ensemble wrapper.
        w_single = e2e_eval_test._tiny_arrow_wrapper()
        w_ens = type("_Ens", (), {"members": (w_single,)})()
        with (
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                cli.generator,
                "load_arrow_model_auto",
                return_value=w_ens,
                autospec=True,
            ),
            mock.patch.object(
                cli.weight_int8, "pack_selection_weight_int8", autospec=True
            ) as mock_pack_int8,
            mock.patch.object(
                cli.e2e_eval,
                "evaluate_e2e_pipeline",
                return_value={
                    "run_name": "r",
                    "n_songs": 1,
                    "n_charts": 1,
                    "modes": {
                        "e2e": {
                            "guardrails_pass": True,
                            "guardrail_failures": [],
                            "e2e_score": 0.9,
                            "ev_f1_20ms": 0.9,
                            "ev_f1_50ms": 0.9,
                            "matched_note_kind_acc": 0.9,
                            "matched_k4_arrow_acc": 0.9,
                            "arrow_dist_match": 0.9,
                            "style_match": 0.9,
                            "density_ratio": 1.0,
                            "n_violations": 0,
                            "pack_monotonicity_rate": 1.0,
                            "sec_per_song": 1.0,
                        }
                    },
                },
                autospec=True,
            ),
        ):
            assert (
                cli.main(
                    [
                        "--training_index_paths",
                        str(idx_path),
                        "--onset_model_path",
                        str(onset_ckpt),
                        "--arrow_model_path",
                        str(arrow_ckpt),
                        "--selection_weight_int8",
                    ]
                )
                == 0
            )
            mock_pack_int8.assert_called_once()
        with (
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                cli.generator,
                "load_arrow_model_auto",
                return_value=w_single,
                autospec=True,
            ),
            mock.patch.object(
                cli.weight_int8, "pack_selection_weight_int8", autospec=True
            ) as mock_pack_int8_s,
            mock.patch.object(
                cli.e2e_eval,
                "evaluate_e2e_pipeline",
                return_value={
                    "run_name": "r",
                    "n_songs": 1,
                    "n_charts": 1,
                    "modes": {
                        "e2e": {
                            "guardrails_pass": True,
                            "guardrail_failures": [],
                            "e2e_score": 0.9,
                            "ev_f1_20ms": 0.9,
                            "ev_f1_50ms": 0.9,
                            "matched_note_kind_acc": 0.9,
                            "matched_k4_arrow_acc": 0.9,
                            "arrow_dist_match": 0.9,
                            "style_match": 0.9,
                            "density_ratio": 1.0,
                            "n_violations": 0,
                            "pack_monotonicity_rate": 1.0,
                            "sec_per_song": 1.0,
                        }
                    },
                },
                autospec=True,
            ),
        ):
            assert (
                cli.main(
                    [
                        "--training_index_paths",
                        str(idx_path),
                        "--onset_model_path",
                        str(onset_ckpt),
                        "--arrow_model_path",
                        str(arrow_ckpt),
                        "--selection_weight_int8",
                    ]
                )
                == 0
            )
            mock_pack_int8_s.assert_called_once()

        # selection_weight_int8 with arrow_model having neither members nor model.
        with (
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                cli.generator,
                "load_arrow_model_auto",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                cli.e2e_eval,
                "evaluate_e2e_pipeline",
                return_value={
                    "run_name": "r",
                    "n_songs": 1,
                    "n_charts": 1,
                    "modes": {
                        "e2e": {
                            "guardrails_pass": True,
                            "guardrail_failures": [],
                            "e2e_score": 0.9,
                            "ev_f1_20ms": 0.9,
                            "ev_f1_50ms": 0.9,
                            "matched_note_kind_acc": 0.9,
                            "matched_k4_arrow_acc": 0.9,
                            "arrow_dist_match": 0.9,
                            "style_match": 0.9,
                            "density_ratio": 1.0,
                            "n_violations": 0,
                            "pack_monotonicity_rate": 1.0,
                            "sec_per_song": 1.0,
                        }
                    },
                },
                autospec=True,
            ),
        ):
            assert (
                cli.main(
                    [
                        "--training_index_paths",
                        str(idx_path),
                        "--onset_model_path",
                        str(onset_ckpt),
                        "--arrow_model_path",
                        str(arrow_ckpt),
                        "--selection_weight_int8",
                    ]
                )
                == 0
            )

        # CUDA offload/restore in both sweep and single-run paths with slot probs.
        import torch

        sweep_cfg = root / "sw.json"
        sweep_cfg.write_text(
            json.dumps([{"selection_s1_slot_prob_gate": 0.7}]), encoding="utf-8"
        )
        rep = {
            "run_name": "sw_0",
            "n_songs": 1,
            "n_charts": 1,
            "modes": {
                "e2e": {
                    "guardrails_pass": True,
                    "guardrail_failures": [],
                    "e2e_score": 0.9,
                    "ev_f1_20ms": 0.9,
                    "ev_f1_50ms": 0.9,
                    "matched_note_kind_acc": 0.9,
                    "matched_k4_arrow_acc": 0.9,
                    "arrow_dist_match": 0.9,
                    "style_match": 0.9,
                    "density_ratio": 1.0,
                    "n_violations": 0,
                    "pack_monotonicity_rate": 1.0,
                    "sec_per_song": 1.0,
                }
            },
        }
        with (
            mock.patch.object(
                cli.runtime,
                "resolve_device",
                return_value=torch.device("cuda", 0),
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                cli.generator,
                "load_arrow_model_auto",
                return_value=w_single,
                autospec=True,
            ),
            mock.patch.object(
                cli.stage_helpers,
                "set_arrow_model_device",
                return_value=True,
                autospec=True,
            ) as mock_set_dev,
            mock.patch.object(
                watchdog, "release_cuda_stage_cache", autospec=True
            ) as mock_rel_cuda,
            mock.patch.object(
                cli.beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                return_value=({}, fake_grid),
                autospec=True,
            ),
            mock.patch.object(
                cli.e2e_eval,
                "evaluate_e2e_decoding_sweep",
                return_value=[rep],
                autospec=True,
            ),
            mock.patch.object(
                cli.e2e_eval, "evaluate_e2e_pipeline", return_value=rep, autospec=True
            ),
        ):
            assert (
                cli.main(
                    [
                        "--training_index_paths",
                        str(idx_path),
                        "--onset_model_path",
                        str(onset_ckpt),
                        "--arrow_model_path",
                        str(arrow_ckpt),
                        "--sweep_config",
                        str(sweep_cfg),
                        "--device",
                        "cuda",
                    ]
                )
                == 0
            )
            assert (
                cli.main(
                    [
                        "--training_index_paths",
                        str(idx_path),
                        "--onset_model_path",
                        str(onset_ckpt),
                        "--arrow_model_path",
                        str(arrow_ckpt),
                        "--selection_s1_slot_prob_gate",
                        "0.7",
                        "--device",
                        "cuda",
                    ]
                )
                == 0
            )
            assert mock_set_dev.call_count == 4
            assert mock_rel_cuda.call_count == 4
            mock_set_dev.return_value = False
            assert (
                cli.main(
                    [
                        "--training_index_paths",
                        str(idx_path),
                        "--onset_model_path",
                        str(onset_ckpt),
                        "--arrow_model_path",
                        str(arrow_ckpt),
                        "--sweep_config",
                        str(sweep_cfg),
                        "--device",
                        "cuda",
                    ]
                )
                == 0
            )
            assert (
                cli.main(
                    [
                        "--training_index_paths",
                        str(idx_path),
                        "--onset_model_path",
                        str(onset_ckpt),
                        "--arrow_model_path",
                        str(arrow_ckpt),
                        "--selection_s1_slot_prob_gate",
                        "0.7",
                        "--device",
                        "cuda",
                    ]
                )
                == 0
            )

        # _resolve_slot_probs_for_cli: cache HITs, cached onsets + missing slot probs,
        # and oracle_grid mode (no save_grid).
        groups = e2e_eval.load_e2e_song_groups([str(idx_path)], split="val")
        song = groups[0]
        c_dir = root / "sp_cache"
        cache = stage1_cache.E2eStage1Cache(c_dir, onset_fingerprint="fp")
        cache.save_grid(
            fake_grid,
            song_key=song.song_key,
            beat_mode="e2e",
            beat_tracker="auto",
            snap_beats=True,
        )
        ch = song.charts[0]
        cache.save_onsets(
            np.array([0.5, 1.0], dtype=np.float64),
            song_key=song.song_key,
            difficulty=ch.difficulty,
            meter=ch.meter,
            target_density=ch.target_density,
            beat_mode="e2e",
            beat_times=fake_grid.beat_times,
        )
        dec = e2e_eval.E2eDecodingConfig(selection_s1_slot_prob_gate=0.7)

        def _fake_pack_sp(*_a: object, **kw: object) -> tuple[dict, object]:
            kw["out_slot_probs"][f"{ch.difficulty}:{ch.meter}:0"] = np.array(
                [0.8, 0.9], dtype=np.float32
            )
            return {f"{ch.difficulty}:{ch.meter}:0": np.array([0.5, 1.0])}, fake_grid

        with mock.patch.object(
            stage1_inference,
            "predict_itgpt_pack_from_audio",
            side_effect=_fake_pack_sp,
            autospec=True,
        ):
            res1 = cli._resolve_slot_probs_for_cli(
                [song],
                modes=("e2e", e2e_eval.MODE_ORACLE_GRID),
                decoding=dec,
                onset_model=object(),
                cache_dir=str(c_dir),
                onset_fingerprint="fp",
                device="cpu",
            )
            # Second call hits cached slot_probs cleanly.
            res2 = cli._resolve_slot_probs_for_cli(
                [song],
                modes=("e2e", e2e_eval.MODE_ORACLE_GRID),
                decoding=dec,
                onset_model=object(),
                cache_dir=str(c_dir),
                onset_fingerprint="fp",
                device="cpu",
            )
        assert res1[song.song_key]["e2e"][0] is not None
        assert res2[song.song_key]["e2e"][0] is not None

        # Empty sp_by_key skips save_slot_probs cleanly (and grid cache miss calls estimate_beats).
        with (
            mock.patch.object(
                cli.beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                return_value=({}, fake_grid),
                autospec=True,
            ),
        ):
            res_empty = cli._resolve_slot_probs_for_cli(
                [song],
                modes=("e2e",),
                decoding=dec,
                onset_model=object(),
                cache_dir=None,
                onset_fingerprint="fp",
                device="cpu",
            )
        assert res_empty[song.song_key]["e2e"] == [None]

        # oracle_onsets mode misses -> does not save_onsets.
        with mock.patch.object(
            stage1_inference,
            "predict_itgpt_pack_from_audio",
            side_effect=_fake_pack_sp,
            autospec=True,
        ):
            res_ora = cli._resolve_slot_probs_for_cli(
                [song],
                modes=(e2e_eval.MODE_ORACLE_ONSETS,),
                decoding=dec,
                onset_model=object(),
                cache_dir=str(root / "ora_cache"),
                onset_fingerprint="fp",
                device="cpu",
            )
        assert res_ora[song.song_key][e2e_eval.MODE_ORACLE_ONSETS][0] is not None


def test_slot_probs_for_cli_scope_releases_cached_kind_planners_on_cuda() -> None:
    import torch

    from stepcovnet.e2e_eval import watchdog
    from stepcovnet.stage2.kind_planner import model as kp_model

    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    chart = e2e_eval.E2eChartGroundTruth(
        song_key="pack/s",
        normalized_id="s",
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
        gt_arrow_codes=np.array([1, 4], dtype=np.int64),
        n_gt_beats=5,
        target_density=0.5,
        gt_beats=np.array([1.0, 2.0], dtype=np.float64),
    )
    song = e2e_eval.E2eSongGroup(
        song_key="pack/s",
        normalized_id="s",
        audio_path="s.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )
    dec = e2e_eval.E2eDecodingConfig(selection_s1_slot_prob_gate=0.1)

    class _FakePlanner:
        def __init__(self) -> None:
            self.offloaded: list[str] = []

        def to(self, dev: str) -> "_FakePlanner":
            self.offloaded.append(str(dev))
            return self

    kp_model.release_cached_kind_planners()
    try:
        # 1) Populated real _PLANNER_CACHE + arrow already CPU -> releases planner & flushes.
        #    cache_dir=None causes _slot_probs_are_fully_cached to return False organically.
        p1 = _FakePlanner()
        kp_model._PLANNER_CACHE[("p_cli.pt", "cuda")] = p1  # type: ignore[assignment]
        with (
            mock.patch.object(
                eval_e2e_charts.beat_tracking,
                "estimate_beats",
                return_value=grid,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                return_value=({}, grid),
                autospec=True,
            ),
            mock.patch.object(
                eval_e2e_charts.stage_helpers,
                "set_arrow_model_device",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                watchdog, "release_cuda_stage_cache", autospec=True
            ) as mock_rel_cuda,
            mock.patch.object(
                eval_e2e_charts.stage_helpers, "set_onset_model_device", autospec=True
            ),
            mock.patch.object(
                eval_e2e_charts.stage_helpers,
                "release_beat_this_cuda_cache",
                autospec=True,
            ) as mock_rel_bt,
            mock.patch.object(
                eval_e2e_charts.stage_helpers,
                "release_hdemucs_cuda_cache",
                autospec=True,
            ) as mock_rel_hd,
            mock.patch.object(
                eval_e2e_charts.ssl_features,
                "release_cached_ssl_models",
                return_value=0,
                autospec=True,
            ) as mock_rel_ssl,
            eval_e2e_charts._cli_slot_probs_scope(
                [song],
                need_slot_probs=True,
                modes=("e2e",),
                decoding=dec,
                onset_model=object(),
                arrow_model=object(),
                cache_dir=None,
                onset_fingerprint="fp",
                device=torch.device("cuda"),
                beat_hmm_params=None,
                restore_onset_device=False,
            ),
        ):
            pass
        assert p1.offloaded == []
        assert len(kp_model._PLANNER_CACHE) == 0
        mock_rel_bt.assert_called_once_with()
        mock_rel_hd.assert_called_once_with()
        mock_rel_ssl.assert_called_once_with(intentional=True)
        # Once on Phase-2->Phase-1 offload, once after Phase-1 finish.
        assert mock_rel_cuda.call_count == 2

        # 2) restore_onset_device=True with arrow offloaded: offloads onset before
        #    restoring arrow even on exception inside Stage-1 pack prediction.
        order: list[str] = []
        with (
            mock.patch.object(
                eval_e2e_charts.beat_tracking,
                "estimate_beats",
                return_value=grid,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=RuntimeError("boom"),
                autospec=True,
            ),
            mock.patch.object(
                eval_e2e_charts.stage_helpers,
                "set_arrow_model_device",
                side_effect=lambda _m, d: (order.append(f"arrow:{d}"), True)[1],
                autospec=True,
            ),
            mock.patch.object(
                eval_e2e_charts.stage_helpers,
                "set_onset_model_device",
                side_effect=lambda _m, d: order.append(f"onset:{d}"),
                autospec=True,
            ),
            mock.patch.object(
                eval_e2e_charts.stage_helpers,
                "release_beat_this_cuda_cache",
                side_effect=lambda: order.append("rel_bt"),
                autospec=True,
            ),
            mock.patch.object(
                eval_e2e_charts.stage_helpers,
                "release_hdemucs_cuda_cache",
                side_effect=lambda: order.append("rel_hd"),
                autospec=True,
            ),
            mock.patch.object(
                eval_e2e_charts.ssl_features,
                "release_cached_ssl_models",
                side_effect=lambda **_kw: (order.append("rel_ssl"), 0)[1],
                autospec=True,
            ),
            mock.patch.object(
                watchdog,
                "release_cuda_stage_cache",
                side_effect=lambda _d: order.append("rel_cuda"),
                autospec=True,
            ),
            pytest.raises(RuntimeError, match="boom"),
            eval_e2e_charts._cli_slot_probs_scope(
                [song],
                need_slot_probs=True,
                modes=("e2e",),
                decoding=dec,
                onset_model=object(),
                arrow_model=object(),
                cache_dir=None,
                onset_fingerprint="fp",
                device=torch.device("cuda"),
                beat_hmm_params=None,
                restore_onset_device=True,
            ),
        ):
            pass
        assert order == [
            "arrow:cpu",
            "rel_cuda",
            "onset:cuda",
            "onset:cpu",
            "rel_bt",
            "rel_hd",
            "rel_ssl",
            "rel_cuda",
            "arrow:cuda",
        ]

        # 3) Orphaned fused CUDA runner with arrow already on CPU and empty planner cache
        #    still triggers eviction and Phase-1 entry CUDA cache flush.
        from stepcovnet.stage2.evaluation import static_runners  # noqa: PLC0415

        orphan_key = (32, 1536, (888_888,))
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[orphan_key] = object()
        try:
            with (
                mock.patch.object(
                    eval_e2e_charts.beat_tracking,
                    "estimate_beats",
                    return_value=grid,
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "predict_itgpt_pack_from_audio",
                    return_value=({}, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    eval_e2e_charts.stage_helpers,
                    "set_arrow_model_device",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_e2e_charts.stage_helpers,
                    "set_onset_model_device",
                    autospec=True,
                ),
                mock.patch.object(
                    eval_e2e_charts.stage_helpers,
                    "release_beat_this_cuda_cache",
                    autospec=True,
                ),
                mock.patch.object(
                    eval_e2e_charts.stage_helpers,
                    "release_hdemucs_cuda_cache",
                    autospec=True,
                ),
                mock.patch.object(
                    eval_e2e_charts.ssl_features,
                    "release_cached_ssl_models",
                    return_value=0,
                    autospec=True,
                ),
                mock.patch.object(
                    watchdog, "release_cuda_stage_cache", autospec=True
                ) as mock_rel_orphan,
                eval_e2e_charts._cli_slot_probs_scope(
                    [song],
                    need_slot_probs=True,
                    modes=("e2e",),
                    decoding=dec,
                    onset_model=object(),
                    arrow_model=object(),
                    cache_dir=None,
                    onset_fingerprint="fp",
                    device=torch.device("cuda"),
                    beat_hmm_params=None,
                    restore_onset_device=False,
                ),
            ):
                pass
            assert orphan_key not in static_runners.FUSED_ENSEMBLE_RUNNER_CACHE
            assert mock_rel_orphan.call_count == 2
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(orphan_key, None)
    finally:
        kp_model.release_cached_kind_planners()
