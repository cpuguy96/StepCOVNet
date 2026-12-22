from __future__ import annotations

import contextlib
import io
import json
import pathlib
from unittest import mock

import numpy as np
import pytest

from stepcovnet.stage2 import (
    aleatoric_kd,
    aleatoric_kd_cache,
    aleatoric_kd_cache_cli,
    constants,
    teacher_bundle_io,
)


def _write_shard(path: pathlib.Path) -> pathlib.Path:
    p1 = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
    p1[:, 0] = 0.7
    p1[:, 1] = 0.3
    teacher_bundle_io.write_teacher_bundle(
        path,
        [("final_data/song_a", "hard", None, p1.astype(np.float16))],
        top_k=256,
        temperature=1.0,
        k4_tta=True,
        blend_mode="probs",
    )
    return path


def test_cache_cli_config_and_validation_errors(tmp_path: pathlib.Path) -> None:
    shard = _write_shard(tmp_path / "id_shard.npz")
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
    rc = aleatoric_kd_cache_cli.main(
        [
            "--shard_bundles",
            str(shard),
            "--config",
            str(cfg),
            "--model_output_dir",
            str(out_dir),
            "--top_k",
            "16",
        ]
    )
    assert rc == 0
    bundle = aleatoric_kd.load_phase3_distill_bundle(
        out_dir / "mg_clean_phase3_top16_jsd.npz"
    )
    assert bundle.get("final_data/song_a", "hard") is not None

    # Passing --output_json with --model_output_dir preserves explicit JSON path.
    custom_json = tmp_path / "custom.json"
    rc_j = aleatoric_kd_cache_cli.main(
        [
            "--shard_bundles",
            str(shard),
            "--config",
            str(cfg),
            "--model_output_dir",
            str(out_dir),
            "--output_json",
            str(custom_json),
        ]
    )
    assert rc_j == 0
    assert custom_json.is_file()

    # Error branches: missing output, both shards and ckpts, meta_stacker w/o config.
    for bad_argv, needle in (
        (["--shard_bundles", str(shard)], "--output"),
        (
            ["--shard_bundles", str(shard), "--checkpoints", "a.pt", "--output", "x"],
            "exactly one",
        ),
        (
            ["--shard_bundles", str(shard), "--meta_stacker", "ms.pt", "--output", "x"],
            "--dataset_config",
        ),
    ):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), pytest.raises(SystemExit) as exc:
            aleatoric_kd_cache_cli.main(bad_argv)
        assert exc.value.code == 2
        assert needle in err.getvalue()


def test_cache_cli_checkpoints_persistent_and_temp_shard_paths(
    tmp_path: pathlib.Path,
) -> None:
    from stepcovnet.stage2 import teacher_cache

    ckpt = tmp_path / "t0" / "best_ema.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"ckpt" * 8)

    def _fake_cache(
        _ckpts: list[str],
        out_p: pathlib.Path,
        shard_output_paths: list[pathlib.Path] | None = None,
        **_: object,
    ) -> None:
        targets = list(shard_output_paths) if shard_output_paths else [out_p]
        p_dummy = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float16)
        p_dummy[:, 0] = 1.0
        for tp in targets:
            teacher_bundle_io.write_teacher_bundle(
                pathlib.Path(tp),
                [("final_data/song_a", "hard", None, p_dummy)],
                top_k=constants.N_ARROW_CLASSES,
                temperature=1.0,
                k4_tta=False,
                blend_mode="probs",
                source_manifests=["data/final_data/training_index_clean.json"],
            )

    shard_dir = tmp_path / "persistent_shards"
    with (
        mock.patch.object(
            aleatoric_kd_cache,
            "validate_distill_inputs",
            return_value=("data/final_data/training_index_clean.json",),
            autospec=True,
        ),
        mock.patch.object(
            teacher_cache,
            "cache_selection_teacher_logits",
            side_effect=_fake_cache,
            autospec=True,
        ),
        mock.patch.object(
            teacher_cache, "is_low_ram_host", return_value=True, autospec=True
        ),
    ):
        out_p = tmp_path / "out_p.npz"
        rc_p = aleatoric_kd_cache_cli.main(
            [
                "--checkpoints",
                str(ckpt),
                "--shard_dir",
                str(shard_dir),
                "--output",
                str(out_p),
            ]
        )
        assert rc_p == 0
        assert out_p.is_file()
        assert list(shard_dir.glob("*.npz"))

        out_t = tmp_path / "out_t.npz"
        rc_t = aleatoric_kd_cache_cli.main(
            [
                "--checkpoints",
                str(ckpt),
                "--output",
                str(out_t),
            ]
        )
        assert rc_t == 0
        assert out_t.is_file()
