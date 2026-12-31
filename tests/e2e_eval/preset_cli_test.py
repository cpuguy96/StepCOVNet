import json
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import cli as eval_e2e_charts
from stepcovnet.e2e_eval import eval_cli
from stepcovnet.generator import presets as generator_presets
from stepcovnet.stage1 import inference as stage1_inference
from tests.e2e_eval import _e2e_eval_helpers as e2e_eval_test


def _mirror_preset_checkpoints(preset_name: str, base_dir: pathlib.Path) -> None:
    loaded = generator_presets.load_preset(preset_name)
    for spec in (*loaded.stage1.models, *loaded.stage2.models):
        p = base_dir / spec.path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ckpt")
    if loaded.stage2.meta_stacker_path:
        mp = base_dir / loaded.stage2.meta_stacker_path
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_bytes(b"meta")
    kp_path = loaded.stage2.decoding.get("selection_kind_planner_path")
    if kp_path:
        kp = base_dir / str(kp_path)
        kp.parent.mkdir(parents=True, exist_ok=True)
        kp.write_bytes(b"stage2a")


def test_parse_args_with_preset_champion_populates_defaults(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = eval_cli.build_parser()
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        _mirror_preset_checkpoints("champion", root)
        champion = generator_presets.load_preset("champion")
        args = eval_cli.parse_args_with_preset(
            parser,
            [
                "--training_index_paths",
                "dummy.json",
                "--preset",
                "champion",
            ],
            base_dir=root,
        )

    assert len(args.onset_model_paths) == len(champion.stage1.models)
    assert args.onset_weights == pytest.approx(
        [m.weight for m in champion.stage1.models]
    )
    assert args.onset_hold_weights == pytest.approx(
        [
            m.hold_weight if m.hold_weight is not None else m.weight
            for m in champion.stage1.models
        ]
    )
    assert args.onset_hold_weights == pytest.approx(
        [0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]
    )
    assert args.s1_quiet_rel_db == pytest.approx(-18.0)
    assert args.s1_quiet_window_sec == pytest.approx(0.25)
    assert len(args.arrow_model_paths) == len(champion.stage2.models)
    assert args.arrow_weights == pytest.approx(
        [m.weight for m in champion.stage2.models]
    )
    assert args.arrow_blend_mode == "probs"
    assert args.arrow_meta_stacker_path is not None
    assert args.arrow_meta_stacker_path.endswith("meta_stacker_step1_8m_mert_1kd.pt")
    assert args.selection_crossover_penalty == pytest.approx(-0.4)
    assert args.selection_note_kind_temperature == pytest.approx(0.45)
    assert args.selection_stream_jump_damping == pytest.approx(0.0)
    assert args.selection_rate_control_bands == "cp0_hihold2_s2ajmp"
    assert args.selection_s1_hold_prior_jump_guard == "preserve_jump_odds"
    assert args.selection_s1_hold_prior_alpha == pytest.approx(3.5)
    assert args.selection_s1_hold_prior_center == pytest.approx(0.48)
    assert args.s1_hold_end_alpha == pytest.approx(1.0)
    assert args.s1_hold_end_center == pytest.approx(0.85)
    assert args.selection_kind_planner_path is not None
    assert args.selection_kind_planner_path.endswith(
        "stage2a_bi_conformer_muq_stems48_s1grid_s42/best_ema.pt"
    )
    assert args.selection_kind_planner_pool_mode == "linear"
    assert args.selection_kind_planner_pool_weight == pytest.approx(0.5)
    assert args.selection_kind_planner_logodds_beta == pytest.approx(0.15)
    assert args.selection_kind_planner_jump_logodds_beta == pytest.approx(0.25)
    assert args.selection_kind_planner_keep_s1_priors is True
    assert args.selection_drum_repeat_guard is True
    assert args.selection_drum_repeat_jack_bonus == pytest.approx(0.6)
    assert args.selection_extreme_twist_penalty == pytest.approx(3.0)
    assert args.selection_doublestep_penalty == pytest.approx(3.0)
    assert args.selection_rep_penalty == pytest.approx(1.07)
    assert args.selection_mbr_beam == 4
    assert args.selection_mbr_mode == "mbr"
    assert args.selection_rate_control is True
    assert args.selection_hold_lookahead == 0
    assert args.selection_fast_jack_penalty == pytest.approx(0.5)
    assert args.selection_fast_jump_overlap_penalty == pytest.approx(1.5)
    assert args.selection_fast_jack_max_ms == pytest.approx(140.0)
    assert args.selection_trill_penalty == pytest.approx(1.0)
    assert args.s1_gap4_nms_prob_cap == pytest.approx(0.85)
    assert not hasattr(args, "selection_roll_threshold")
    out = capsys.readouterr().out
    assert "skipped non-E2E preset keys" in out
    assert "selection_roll_threshold" in out
    assert "selection_fast_jack_penalty" not in out
    assert "selection_fast_jump_overlap_penalty" not in out
    assert "selection_fast_jack_max_ms" not in out
    assert "selection_trill_penalty" not in out


def test_parse_args_with_preset_explicit_cli_overrides_win() -> None:
    parser = eval_cli.build_parser()
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        _mirror_preset_checkpoints("champion", root)
        args = eval_cli.parse_args_with_preset(
            parser,
            [
                "--training_index_paths",
                "dummy.json",
                "--preset",
                "champion",
                "--selection_hold_lookahead",
                "4",
                "--seeds",
                "42,137",
                "--selection_note_kind_temperature",
                "1.0",
                "--no-selection_rate_control",
                "--s1_quiet_rel_db",
                "-24.0",
                "--onset_model_path",
                "custom_s1.pt",
                "--arrow_model_path",
                "custom_s2.pt",
            ],
            base_dir=root,
        )

    assert args.selection_hold_lookahead == 4
    assert args.seeds == [42, 137]
    assert args.selection_note_kind_temperature == pytest.approx(1.0)
    assert args.selection_rate_control is False
    assert args.s1_quiet_rel_db == pytest.approx(-24.0)
    assert args.onset_model_path == "custom_s1.pt"
    assert args.onset_model_paths is None
    assert args.onset_weights is None
    assert args.onset_hold_weights is None
    assert args.arrow_model_path == "custom_s2.pt"
    assert args.arrow_model_paths is None
    assert args.arrow_weights is None
    assert args.arrow_meta_stacker_path is None
    # Non-overridden preset fields remain intact.
    assert args.selection_stream_jump_damping == pytest.approx(0.0)
    assert args.selection_rate_control_bands == "cp0_hihold2_s2ajmp"
    assert args.selection_kind_planner_jump_logodds_beta == pytest.approx(0.25)
    assert args.selection_drum_repeat_guard is True
    assert args.selection_drum_repeat_jack_bonus == pytest.approx(0.6)
    assert args.selection_s1_hold_prior_jump_guard == "preserve_jump_odds"
    assert args.s1_hold_end_alpha == pytest.approx(1.0)
    assert args.s1_hold_end_center == pytest.approx(0.85)


def test_parse_args_with_preset_errors_and_seeds_variants() -> None:
    parser = eval_cli.build_parser()
    assert parser.parse_args(
        ["--training_index_paths", "dummy.json", "--seeds", "42", "137"]
    ).seeds == [42, 137]
    assert parser.parse_args(
        ["--training_index_paths", "dummy.json", "--seeds", "42,137", "999"]
    ).seeds == [42, 137, 999]
    with pytest.raises(SystemExit):
        parser.parse_args(["--training_index_paths", "dummy.json", "--seeds", "abc"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--training_index_paths", "dummy.json", "--seeds", ","])
    with pytest.raises(SystemExit):
        eval_cli.parse_args_with_preset(
            parser,
            [
                "--training_index_paths",
                "dummy.json",
                "--preset",
                "nonexistent_preset_xyz",
            ],
        )


def test_eval_e2e_charts_main_loads_preset_file_and_applies_overrides() -> None:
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
        s2_a = root / "s2_a.pt"
        s2_b = root / "s2_b.pt"
        ms_p = root / "meta.pt"
        for p in (s1_a, s1_b, s2_a, s2_b, ms_p):
            p.write_bytes(b"ckpt")

        preset_path = root / "test_preset.json"
        preset_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "name": "test_champ",
                    "version": "1",
                    "description": "unit test preset",
                    "stage1": {
                        "models": [
                            {"path": str(s1_a), "weight": 0.6, "hold_weight": 0.2},
                            {"path": str(s1_b), "weight": 0.4, "hold_weight": 0.8},
                        ],
                        "threshold": 0.5,
                        "s1_quiet_rel_db": -18.0,
                        "s1_quiet_window_sec": 0.25,
                    },
                    "stage2": {
                        "models": [
                            {"path": str(s2_a), "weight": 0.7},
                            {"path": str(s2_b), "weight": 0.3},
                        ],
                        "blend_mode": "probs",
                        "meta_stacker_path": str(ms_p),
                        "decoding": {
                            "selection_note_kind_temperature": 0.3,
                            "selection_stream_jump_damping": 0.5,
                            "selection_rate_control_bands": "cp0_hihold2",
                            "selection_s1_hold_prior_jump_guard": "preserve_jump_odds",
                            "s1_hold_end_alpha": 0.5,
                            "s1_hold_end_center": 0.85,
                            "selection_hold_lookahead": 0,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        out_json = root / "report.json"
        fake_grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        arrow_wrapper = e2e_eval_test._tiny_arrow_wrapper()
        captured_eval_kw: dict[str, object] = {}

        def _fake_eval(*_args: object, **kwargs: object) -> dict[str, object]:
            captured_eval_kw.update(kwargs)
            return {
                "schema_version": "e2e_eval_v1",
                "run_name": kwargs.get("run_name", ""),
                "n_songs": 1,
                "n_charts": 1,
                "modes": {},
                "metadata": kwargs.get("metadata", {}),
            }

        with (
            mock.patch.object(
                stage1_inference,
                "load_onset_models_auto",
                return_value=object(),
                autospec=True,
            ) as mock_s1,
            mock.patch.object(
                generator,
                "load_arrow_models_auto",
                return_value=arrow_wrapper,
                autospec=True,
            ) as mock_s2,
            mock.patch.object(
                eval_e2e_charts.e2e_eval,
                "evaluate_e2e_pipeline",
                side_effect=_fake_eval,
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ),
        ):
            rc = eval_e2e_charts.main(
                [
                    "--training_index_paths",
                    str(idx_path),
                    "--preset",
                    str(preset_path),
                    "--selection_hold_lookahead",
                    "4",
                    "--seeds",
                    "42,137",
                    "--modes",
                    "e2e",
                    "--device",
                    "cpu",
                    "--output",
                    str(out_json),
                ]
            )
            assert rc == 0

        assert mock_s1.call_args.kwargs["hold_weights"] == pytest.approx([0.2, 0.8])
        assert mock_s1.call_args.kwargs["weights"] == pytest.approx([0.6, 0.4])
        assert mock_s2.call_args.kwargs["weights"] == pytest.approx([0.7, 0.3])
        assert mock_s2.call_args.kwargs["blend_mode"] == "probs"
        assert mock_s2.call_args.kwargs["meta_stacker_path"] == str(ms_p.resolve())
        dec = captured_eval_kw["decoding"]
        assert dec.s1_quiet_rel_db == pytest.approx(-18.0)  # type: ignore[union-attr]
        assert dec.selection_note_kind_temperature == pytest.approx(0.3)  # type: ignore[union-attr]
        assert dec.selection_stream_jump_damping == pytest.approx(0.5)  # type: ignore[union-attr]
        assert dec.selection_rate_control_bands == "cp0_hihold2"  # type: ignore[union-attr]
        assert dec.selection_s1_hold_prior_jump_guard == "preserve_jump_odds"  # type: ignore[union-attr]
        assert dec.s1_hold_end_alpha == pytest.approx(0.5)  # type: ignore[union-attr]
        assert dec.s1_hold_end_center == pytest.approx(0.85)  # type: ignore[union-attr]
        assert dec.selection_hold_lookahead == 4  # type: ignore[union-attr]
        assert captured_eval_kw["seeds"] == [42, 137]
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        assert rep["metadata"]["preset"] == str(preset_path)
