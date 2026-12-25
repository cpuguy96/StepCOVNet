from __future__ import annotations

import json
import pathlib
import subprocess
from unittest import mock

import pytest

from tools.research import colab_e2e_eval_job


def test_deep_merge_preserves_sibling_decoding_and_extra_kwargs() -> None:
    preset = {
        "stage1": {
            "models": [{"path": "old.pt", "weight": 1.0}],
            "threshold": 0.5,
            "extra_kwargs": {"snap_beats": True, "beat_tracker": "auto"},
        },
        "stage2": {
            "models": [{"path": "s2_old.pt", "weight": 1.0}],
            "decoding": {
                "selection_mbr_beam": 4,
                "selection_doublestep_penalty": 3.0,
                "selection_s1_hold_prior_alpha": 2.4,
                "selection_s1_hold_prior_center": 0.48,
            },
        },
    }
    overrides = {
        "stage1": {
            "models": [{"path": "new.pt", "weight": 1.0}],
            "extra_kwargs": {"snap_beats": False},
        },
        "stage2": {"decoding": {"selection_s1_hold_prior_center": 0.38}},
    }
    merged = colab_e2e_eval_job.deep_merge_dict(preset, overrides)
    assert merged["stage1"]["models"] == [{"path": "new.pt", "weight": 1.0}]
    assert merged["stage1"]["extra_kwargs"] == {
        "snap_beats": False,
        "beat_tracker": "auto",
    }
    assert merged["stage2"]["decoding"]["selection_s1_hold_prior_center"] == 0.38


def test_ensure_remote_paths_symlink_existing_and_missing(
    tmp_path: pathlib.Path,
) -> None:
    src_dir = tmp_path / "src_data"
    src_dir.mkdir()
    empty_dst = tmp_path / "empty_dst"
    empty_dst.mkdir()
    colab_e2e_eval_job.ensure_remote_paths(
        {"symlinks": [{"src": str(src_dir), "dst": str(empty_dst)}]}
    )
    assert empty_dst.is_symlink()
    assert empty_dst.resolve() == src_dir.resolve()

    # Re-running when already present is a no-op.
    colab_e2e_eval_job.ensure_remote_paths(
        {"symlinks": [{"src": str(src_dir), "dst": str(empty_dst)}]}
    )

    with pytest.raises(FileNotFoundError, match="Symlink source missing"):
        colab_e2e_eval_job.ensure_remote_paths(
            {
                "symlinks": [
                    {
                        "src": str(tmp_path / "missing"),
                        "dst": str(tmp_path / "new_dst"),
                    }
                ]
            }
        )


def test_build_eval_cmd_all_options_and_seeds() -> None:
    preset = {
        "stage1": {
            "models": [{"path": "s1.pt", "weight": 1.0, "hold_weight": 0.5}],
            "threshold": 0.45,
            "s1_quiet_rel_db": -20.0,
            "s1_quiet_window_sec": 0.3,
            "extra_kwargs": {"non_cli_ignored": 1},
        },
        "stage2": {
            "models": [{"path": "s2.pt", "weight": 1.0}],
            "blend_mode": "probs",
            "meta_stacker_path": "ms.pt",
            "decoding": {
                "selection_mbr_beam": 4,
                "selection_rate_control": True,
                "selection_enable_rollout": False,
                "use_mert_cache": True,
                "force_beat_grid": False,
            },
        },
    }
    suite = {
        "name": "allpad_2seed",
        "training_index_paths": ["data/final_data/training_index.json"],
        "split": "val",
        "modes": ["e2e"],
        "seeds": [42, 137],
        "exclude_bundles": ["b1"],
        "exclude_difficulties": ["easy"],
        "exclude_normalized_ids": ["s0"],
        "cache_dir": "cache_d",
    }
    cmd = colab_e2e_eval_job.build_eval_cmd(
        preset, suite, pathlib.Path("out.json"), device="cuda"
    )
    assert cmd[cmd.index("--seeds") : cmd.index("--seeds") + 3] == [
        "--seeds",
        "42",
        "137",
    ]
    assert "--onset_hold_weights" in cmd
    assert "--arrow_blend_mode" in cmd
    assert "--arrow_meta_stacker_path" in cmd
    assert "--exclude_bundles" in cmd
    assert "--cache_dir" in cmd
    assert "--threshold" in cmd
    assert "--s1_quiet_rel_db" in cmd
    assert "--non_cli_ignored" not in cmd

    # Boolean and BooleanOptionalAction knob branches (including store_true=False).
    cmd_bool = colab_e2e_eval_job.build_eval_cmd(
        {
            "stage1": {"models": [{"path": "s1.pt", "weight": 1.0}]},
            "stage2": {
                "models": [{"path": "s2.pt", "weight": 1.0}],
                "decoding": {
                    "use_mert_cache": False,
                    "force_beat_grid": True,
                    "selection_allow_empty": False,
                    "selection_greedy": True,
                    "selection_weight_int8": False,
                },
            },
        },
        {**suite, "extra_args": ["--seeds", "7", "9"]},
        pathlib.Path("out.json"),
        device="cpu",
    )
    assert cmd_bool.count("--seeds") == 1
    assert cmd_bool[cmd_bool.index("--seeds") : cmd_bool.index("--seeds") + 3] == [
        "--seeds",
        "7",
        "9",
    ]

    cmd_eq = colab_e2e_eval_job.build_eval_cmd(
        preset,
        {**suite, "extra_args": ["--seeds=7"]},
        pathlib.Path("out.json"),
        device="cpu",
    )
    assert "--seeds" not in cmd_eq
    assert "--seeds=7" in cmd_eq

    cmd_scalar = colab_e2e_eval_job.build_eval_cmd(
        preset, {**suite, "seeds": 42}, pathlib.Path("out.json"), device="cpu"
    )
    assert cmd_scalar[
        cmd_scalar.index("--seeds") : cmd_scalar.index("--seeds") + 2
    ] == [
        "--seeds",
        "42",
    ]

    cmd_empty_seeds = colab_e2e_eval_job.build_eval_cmd(
        preset, {**suite, "seeds": []}, pathlib.Path("out.json"), device="cpu"
    )
    assert "--seeds" not in cmd_empty_seeds

    for bad_seeds in ("42", True):
        with pytest.raises(ValueError):
            colab_e2e_eval_job.build_eval_cmd(
                preset,
                {**suite, "seeds": bad_seeds},
                pathlib.Path("out.json"),
                device="cuda",
            )


def test_colab_e2e_eval_job_main_success_and_failure(tmp_path: pathlib.Path) -> None:
    preset_path = tmp_path / "preset.json"
    preset_path.write_text(
        json.dumps(
            {
                "stage1": {"models": [{"path": "s1.pt", "weight": 1.0}]},
                "stage2": {"models": [{"path": "s2.pt", "weight": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "preset_path": str(preset_path),
                "preset_overrides": {"stage1": {"threshold": 0.4}},
                "suites": [
                    {
                        "name": "id_suite",
                        "training_index_paths": ["data/final_data/training_index.json"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    # Pre-existing src path exercises the `if src_path not in sys.path:` false branch.
    import sys

    src_abs = str(pathlib.Path("src").resolve())
    inserted = False
    if src_abs not in sys.path:
        sys.path.insert(0, src_abs)
        inserted = True

    def _fake_ok(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        out_p = pathlib.Path(cmd[cmd.index("--output") + 1])
        out_p.write_text(
            json.dumps({"modes": {"e2e": {"joint_score": 0.85, "other": 1}}}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0)

    with mock.patch.object(subprocess, "run", side_effect=_fake_ok, autospec=True):
        rc = colab_e2e_eval_job.main(
            ["--config", str(spec_path), "--model_output_dir", str(out_dir)]
        )
    assert rc == 0
    summary = json.loads((out_dir / "e2e_summary.json").read_text(encoding="utf-8"))
    assert summary["suites"]["id_suite"]["modes"]["e2e"] == {"joint_score": 0.85}

    # Missing output JSON still succeeds without crashing.
    out_dir2 = tmp_path / "out2"
    with mock.patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess([], 0),
        autospec=True,
    ):
        rc2 = colab_e2e_eval_job.main(
            ["--config", str(spec_path), "--model_output_dir", str(out_dir2)]
        )
    assert rc2 == 0
    summary2 = json.loads((out_dir2 / "e2e_summary.json").read_text(encoding="utf-8"))
    assert summary2["suites"] == {}

    # Non-zero subprocess exit propagates immediately.
    with mock.patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess([], 3),
        autospec=True,
    ):
        rc3 = colab_e2e_eval_job.main(
            ["--config", str(spec_path), "--model_output_dir", str(out_dir2)]
        )
    assert rc3 == 3
    if inserted:
        sys.path.remove(src_abs)

    # First-time insertion branch when src_abs is absent from sys.path + no preset_overrides.
    spec_no_ov = tmp_path / "spec_no_ov.json"
    spec_no_ov.write_text(
        json.dumps(
            {
                "preset_path": str(preset_path),
                "suites": [
                    {
                        "name": "id_suite",
                        "training_index_paths": ["data/final_data/training_index.json"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with (
        mock.patch.object(sys, "path", []),
        mock.patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0),
            autospec=True,
        ),
    ):
        rc4 = colab_e2e_eval_job.main(
            ["--config", str(spec_no_ov), "--model_output_dir", str(out_dir2)]
        )
    assert rc4 == 0
