from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from stepcovnet.stage2 import aleatoric_kd, constants, teacher_bundle_io

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_CACHE_SCRIPT = _REPO_ROOT / "scripts" / "cache_phase3_distill_targets.py"


def test_cache_cli_accepts_config_and_model_output_dir(tmp_path: pathlib.Path) -> None:
    p1 = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
    p1[:, 0] = 0.7
    p1[:, 1] = 0.3
    shard = tmp_path / "id_shard.npz"
    teacher_bundle_io.write_teacher_bundle(
        shard,
        [("final_data/song_a", "hard", None, p1.astype(np.float16))],
        top_k=256,
        temperature=1.0,
        k4_tta=True,
        blend_mode="probs",
    )
    cfg = tmp_path / "id_cfg.json"
    cfg.write_text(
        json.dumps(
            {
                "dataset": {
                    "training_index_path": "data/final_data/training_index_clean.json",
                    "data_root": "data/final_data",
                    "extra_sources": [],
                }
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "run_out"
    res = subprocess.run(
        [
            sys.executable,
            str(_CACHE_SCRIPT),
            "--shard_bundles",
            str(shard),
            "--config",
            str(cfg),
            "--model_output_dir",
            str(out_dir),
            "--top_k",
            "16",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    npz_path = out_dir / "mg_clean_phase3_top16_jsd.npz"
    json_path = out_dir / "mg_clean_phase3_top16_jsd.json"
    assert npz_path.is_file()
    assert json_path.is_file()
    bundle = aleatoric_kd.load_phase3_distill_bundle(npz_path)
    assert bundle.get("final_data/song_a", "hard") is not None


def test_cache_cli_requires_output_or_model_output_dir(tmp_path: pathlib.Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "cache_phase3_distill_targets_cli_test_mod", _CACHE_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    err = io.StringIO()
    with contextlib.redirect_stderr(err), pytest.raises(SystemExit) as exc_info:
        mod.main(["--shard_bundles", str(tmp_path / "missing.npz")])
    assert exc_info.value.code == 2
    assert "--output" in err.getvalue()
