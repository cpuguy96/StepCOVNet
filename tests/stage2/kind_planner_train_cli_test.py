from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config as s2_cfg
from stepcovnet.stage2 import constants, kind_planner_train_cli
from stepcovnet.stage2 import kind_planner_features as kpf
from stepcovnet.stage2.datasets import loader as s2_loader


def _write_tiny_pool(
    pool_dir: pathlib.Path, *, n_charts: int = 2, length: int = 8
) -> kpf.Stage2AChartPool:
    pool_dir.mkdir(parents=True, exist_ok=True)
    total = n_charts * length
    charts = [
        {
            "offset": i * length,
            "length": length,
            "audio_path": f"s{i}.ogg",
            "difficulty": "challenge",
            "suite": "allpad" if i % 2 == 0 else "id_mg",
        }
        for i in range(n_charts)
    ]
    (pool_dir / "meta.json").write_text(
        json.dumps({"charts": charts}), encoding="utf-8"
    )
    np.save(
        pool_dir / "rhythm.npy",
        np.zeros((total, kpf.RHYTHM_FEATURE_DIM), dtype=np.float32),
    )
    np.save(
        pool_dir / "muq_unique.npy",
        np.zeros((total, kpf.MUQ_POOLED_DIM), dtype=np.float16),
    )
    np.save(pool_dir / "muq_row_idx.npy", np.arange(total, dtype=np.int64))
    np.save(
        pool_dir / "stems.npy",
        np.zeros((total, kpf.STEMS_POOLED_DIM), dtype=np.float16),
    )
    np.save(pool_dir / "kind.npy", np.zeros((total,), dtype=np.int8))
    np.save(pool_dir / "hold_active.npy", np.zeros((total,), dtype=np.float32))
    np.save(pool_dir / "is_jump.npy", np.zeros((total,), dtype=np.float32))
    return kpf.Stage2AChartPool(pool_dir)


def test_kind_planner_train_cli_main_rdrop_and_no_rdrop(
    tmp_path: pathlib.Path,
) -> None:
    exp = s2_cfg.SelectionExperimentConfig(
        dataset=s2_cfg.SelectionDatasetConfig(
            training_index_path="data/final_data/training_index.json",
            data_root="data/final_data",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
        ),
        model=s2_cfg.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_ITGPT),
        run=s2_cfg.SelectionRunConfig(),
    )
    base_cfg = tmp_path / "base.json"
    base_cfg.write_text(json.dumps(exp.as_dict()), encoding="utf-8")
    planner_cfg = tmp_path / "planner.json"
    planner_cfg.write_text(
        json.dumps(
            {
                "d_model": 16,
                "n_heads": 4,
                "n_layers": 1,
                "epochs": 2,
                "unknown_key": 123,
            }
        ),
        encoding="utf-8",
    )
    pool = _write_tiny_pool(tmp_path / "pool")
    out_rdrop = tmp_path / "out_rdrop"
    out_plain = tmp_path / "out_plain"

    with (
        mock.patch.object(
            s2_loader, "load_selection_split", return_value=[], autospec=True
        ),
        mock.patch.object(
            kpf, "build_or_load_chart_pool", return_value=pool, autospec=True
        ),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
    ):
        rc = kind_planner_train_cli.main(
            [
                "--config",
                str(planner_cfg),
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(out_rdrop),
                "--use_stems48",
                "--batch_size",
                "2",
                "--warmup_epochs",
                "1",
                "--rdrop_weight",
                "0.3",
                "--device",
                "cpu",
            ]
        )
    assert rc == 0
    assert (out_rdrop / "best_ema.pt").is_file()
    assert (out_rdrop / "val_metrics.json").is_file()

    with (
        mock.patch.object(
            s2_loader, "load_selection_split", return_value=[], autospec=True
        ),
        mock.patch.object(
            kpf, "build_or_load_chart_pool", return_value=pool, autospec=True
        ),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
    ):
        rc2 = kind_planner_train_cli.main(
            [
                "--config",
                str(base_cfg),
                "--output_dir",
                str(out_plain),
                "--d_model",
                "16",
                "--n_heads",
                "4",
                "--n_layers",
                "1",
                "--epochs",
                "1",
                "--batch_size",
                "2",
                "--rdrop_weight",
                "0.0",
                "--device",
                "cpu",
            ]
        )
    assert rc2 == 0
    metrics = json.loads((out_plain / "val_metrics.json").read_text(encoding="utf-8"))
    assert "final_allpad_104" in metrics


def test_kind_planner_train_cli_long_seq_prefetch_and_preload(
    tmp_path: pathlib.Path,
) -> None:
    exp = s2_cfg.SelectionExperimentConfig(
        dataset=s2_cfg.SelectionDatasetConfig(
            training_index_path="data/final_data/training_index.json",
            data_root="data/final_data",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
        ),
        model=s2_cfg.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_ITGPT),
        run=s2_cfg.SelectionRunConfig(),
    )
    base_cfg = tmp_path / "base.json"
    base_cfg.write_text(json.dumps(exp.as_dict()), encoding="utf-8")
    # 7 charts -> hits prefetch queue refill (next_submit < len(batches)) with batch_size=1.
    # length=2050 on training pool hits _snap_bucket fallback + random crop (n > max_len).
    train_pool = _write_tiny_pool(tmp_path / "tr_pool", n_charts=7, length=2050)
    val_pool = _write_tiny_pool(tmp_path / "va_pool", n_charts=2, length=8)
    out_dir = tmp_path / "out_long"

    def _pool_for(
        _charts: object, cache_root: str, split_tag: str
    ) -> kpf.Stage2AChartPool:
        return train_pool if split_tag == "train_mg_clean" else val_pool

    eval_calls = {"n": 0}
    real_eval = kind_planner_train_cli.evaluate_pool

    def _fake_eval(*args: object, **kwargs: object) -> dict[str, dict[str, float]]:
        eval_calls["n"] += 1
        res = real_eval(*args, **kwargs)  # type: ignore[arg-type]
        if eval_calls["n"] == 1:
            for key in res:
                res[key]["nll"] = 1.0
                res[key]["kind_acc"] = 0.5
        elif eval_calls["n"] == 2:
            for key in res:
                res[key]["nll"] = 999.0
                res[key]["kind_acc"] = -1.0
        return res

    with (
        mock.patch.object(
            s2_loader, "load_selection_split", return_value=[], autospec=True
        ),
        mock.patch.object(
            kpf, "build_or_load_chart_pool", side_effect=_pool_for, autospec=True
        ),
        mock.patch.object(
            kind_planner_train_cli,
            "evaluate_pool",
            side_effect=_fake_eval,
            autospec=True,
        ),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
    ):
        rc = kind_planner_train_cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(out_dir),
                "--use_stems48",
                "--d_model",
                "16",
                "--n_heads",
                "4",
                "--n_layers",
                "1",
                "--epochs",
                "2",
                "--batch_size",
                "1",
                "--rdrop_weight",
                "0.0",
                "--device",
                "cpu",
            ]
        )
    assert rc == 0
    assert (out_dir / "best_ema.pt").is_file()
    assert (out_dir / "best_kind_ema.pt").is_file()
