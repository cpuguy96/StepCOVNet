from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config as s2_cfg
from stepcovnet.stage2 import constants
from stepcovnet.stage2.datasets import loader as s2_loader
from stepcovnet.stage2.kind_planner import features as kpf
from stepcovnet.stage2.kind_planner import train_cli as kind_planner_train_cli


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


def test_kind_planner_train_cli_preload_and_cuda_branches(
    tmp_path: pathlib.Path,
) -> None:
    import io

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
    pool_hi = _write_tiny_pool(tmp_path / "pool_hi")
    pool_lo = _write_tiny_pool(tmp_path / "pool_lo")
    out_hi = tmp_path / "out_hi"

    orig_open = pathlib.Path.open
    orig_device = torch.device
    orig_to_m = torch.nn.Module.to
    orig_to_t = torch.Tensor.to
    orig_zeros = torch.zeros
    orig_pin = torch.Tensor.pin_memory

    def _meminfo_open(self_p: pathlib.Path, *a: object, **kw: object) -> object:
        if str(self_p) == "/proc/meminfo":
            return io.StringIO("Other: 1 kB\nMemAvailable: 33554432 kB\n")
        return orig_open(self_p, *a, **kw)  # type: ignore[arg-type]

    def _meminfo_no_key(self_p: pathlib.Path, *a: object, **kw: object) -> object:
        if str(self_p) == "/proc/meminfo":
            return io.StringIO("Other: 1 kB\n")
        return orig_open(self_p, *a, **kw)  # type: ignore[arg-type]

    fake_cuda_dev = orig_device("cuda", 0)

    def _fake_m_to(
        self_m: torch.nn.Module, *a: object, **kw: object
    ) -> torch.nn.Module:
        new_a = tuple(
            orig_device("cpu") if isinstance(x, orig_device) and x.type == "cuda" else x
            for x in a
        )
        new_kw = {
            k: (
                orig_device("cpu")
                if isinstance(v, orig_device) and v.type == "cuda"
                else v
            )
            for k, v in kw.items()
        }
        return orig_to_m(self_m, *new_a, **new_kw)  # type: ignore[arg-type]

    def _fake_t_to(self_t: torch.Tensor, *a: object, **kw: object) -> torch.Tensor:
        new_a = tuple(
            orig_device("cpu") if isinstance(x, orig_device) and x.type == "cuda" else x
            for x in a
        )
        new_kw = {
            k: (
                orig_device("cpu")
                if isinstance(v, orig_device) and v.type == "cuda"
                else v
            )
            for k, v in kw.items()
        }
        return orig_to_t(self_t, *new_a, **new_kw)  # type: ignore[arg-type]

    def _fake_zeros(*a: object, **kw: object) -> torch.Tensor:
        dev = kw.get("device")
        if isinstance(dev, orig_device) and dev.type == "cuda":
            kw["device"] = orig_device("cpu")
        return orig_zeros(*a, **kw)  # type: ignore[arg-type]

    orig_eval_pool = kind_planner_train_cli.evaluate_pool

    def _cpu_eval_pool(*a: object, **kw: object) -> dict[str, dict[str, float]]:
        kw["device"] = orig_device("cpu")
        return orig_eval_pool(*a, **kw)  # type: ignore[arg-type]

    del fake_cuda_dev
    orig_matmul_tf32 = getattr(torch.backends.cuda.matmul, "allow_tf32", False)
    orig_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    orig_load = torch.load
    try:
        with (
            mock.patch.object(
                s2_loader, "load_selection_split", return_value=[], autospec=True
            ),
            mock.patch.object(
                kpf, "build_or_load_chart_pool", return_value=pool_hi, autospec=True
            ),
            mock.patch.object(
                kind_planner_train_cli,
                "evaluate_pool",
                side_effect=_cpu_eval_pool,
                autospec=True,
            ),
            mock.patch.object(pathlib.Path, "open", new=_meminfo_open),
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(torch.cuda, "manual_seed_all", autospec=True),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(8, 0), autospec=True
            ),
            mock.patch.object(
                torch.cuda, "get_device_name", return_value="Fake GPU", autospec=True
            ),
            mock.patch.object(
                torch.cuda, "is_bf16_supported", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch,
                "load",
                side_effect=lambda f, **kw: orig_load(
                    f, **{**kw, "map_location": "cpu"}
                ),
                autospec=True,
            ),
            mock.patch.object(torch.cuda, "synchronize", autospec=True),
            mock.patch.object(
                torch.accelerator,
                "current_accelerator",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(torch.nn.Module, "to", new=_fake_m_to),
            mock.patch.object(torch.Tensor, "to", new=_fake_t_to),
            mock.patch.object(torch, "zeros", new=_fake_zeros),
            mock.patch.object(torch.Tensor, "pin_memory", new=lambda self_t: self_t),
        ):
            rc_hi = kind_planner_train_cli.main(
                [
                    "--base_config",
                    str(base_cfg),
                    "--output_dir",
                    str(out_hi),
                    "--use_stems48",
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
                    "cuda",
                ]
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
    assert rc_hi == 0
    del orig_pin

    # Cover MemAvailable missing branch (291->295) + use_stems48=False in preload (300->302).
    with (
        mock.patch.object(
            s2_loader, "load_selection_split", return_value=[], autospec=True
        ),
        mock.patch.object(
            kpf, "build_or_load_chart_pool", return_value=pool_lo, autospec=True
        ),
        mock.patch.object(pathlib.Path, "open", new=_meminfo_no_key),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
    ):
        rc_lo = kind_planner_train_cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(tmp_path / "out_lo"),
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
    assert rc_lo == 0

    with (
        mock.patch.object(
            s2_loader, "load_selection_split", return_value=[], autospec=True
        ),
        mock.patch.object(
            kpf, "build_or_load_chart_pool", return_value=pool_lo, autospec=True
        ),
        mock.patch.object(pathlib.Path, "open", new=_meminfo_open),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
    ):
        rc_ns = kind_planner_train_cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(tmp_path / "out_ns"),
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
    assert rc_ns == 0

    # Cover OSError fallback on /proc/meminfo (307-308).
    def _meminfo_oserror(self_p: pathlib.Path, *a: object, **kw: object) -> object:
        if str(self_p) == "/proc/meminfo":
            raise OSError("no procfs")
        return orig_open(self_p, *a, **kw)  # type: ignore[arg-type]

    with (
        mock.patch.object(
            s2_loader, "load_selection_split", return_value=[], autospec=True
        ),
        mock.patch.object(
            kpf, "build_or_load_chart_pool", return_value=pool_lo, autospec=True
        ),
        mock.patch.object(pathlib.Path, "open", new=_meminfo_oserror),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
    ):
        rc_err = kind_planner_train_cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(tmp_path / "out_err"),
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
    assert rc_err == 0


def test_kind_planner_train_cli_aux_slot48_and_validation_branches(
    tmp_path: pathlib.Path,
) -> None:
    import io

    import pytest

    # _safe_pearson constant and non-constant branches (202-203).
    assert kind_planner_train_cli._safe_pearson([1.0, 1.0], [0.0, 1.0]) == 0.0
    assert kind_planner_train_cli._safe_pearson([1.0, 2.0], [1.0, 2.0]) > 0.99

    # Pool missing accomp_hpss / spectral guards (84, 86).
    base_pool = _write_tiny_pool(tmp_path / "pool_missing")
    with pytest.raises(ValueError, match="accomp_hpss.npy"):
        kind_planner_train_cli._collate_charts(
            base_pool,
            [0],
            max_len=8,
            use_stems48=False,
            use_accomp_hpss48=True,
            training=False,
        )
    with pytest.raises(ValueError, match="spectral.npy"):
        kind_planner_train_cli._collate_charts(
            base_pool,
            [0],
            max_len=8,
            use_stems48=False,
            use_spectral48_44k=True,
            training=False,
        )

    # Build pool containing both accomp_hpss.npy and spectral.npy.
    full_dir = tmp_path / "pool_full"
    full_pool = _write_tiny_pool(full_dir)
    total = 16
    np.save(
        full_dir / "accomp_hpss.npy",
        np.zeros((total, kpf.ACCOMP_HPSS_POOLED_DIM), dtype=np.float16),
    )
    np.save(
        full_dir / "spectral.npy",
        np.zeros((total, kpf.SPECTRAL48_44K_POOLED_DIM), dtype=np.float16),
    )
    full_pool = kpf.Stage2AChartPool(full_dir)

    # Augmentation packing with stems=False + accomp_hpss/spectral permutations (124->126, 150->163, 152->156).
    rng = np.random.default_rng(0)
    b_none = kind_planner_train_cli._collate_charts(
        full_pool,
        [0],
        max_len=8,
        use_stems48=False,
        use_accomp_hpss48=False,
        use_spectral48_44k=False,
        training=True,
        rng=rng,
        s1_grid_drop_prob=0.1,
    )
    b_hp = kind_planner_train_cli._collate_charts(
        full_pool,
        [0],
        max_len=8,
        use_stems48=False,
        use_accomp_hpss48=True,
        use_spectral48_44k=False,
        training=True,
        rng=rng,
        s1_grid_drop_prob=0.1,
    )
    b_sp = kind_planner_train_cli._collate_charts(
        full_pool,
        [0],
        max_len=8,
        use_stems48=False,
        use_accomp_hpss48=False,
        use_spectral48_44k=True,
        training=True,
        rng=rng,
        s1_grid_drop_prob=0.1,
    )
    assert "stems" not in b_none and "accomp_hpss" in b_hp and "spectral" in b_sp

    # _maybe_preload_train_pool preloads accomp_hpss and spectral when RAM >= 20 GiB (596, 598).
    orig_open = pathlib.Path.open

    def _meminfo_high(self_p: pathlib.Path, *a: object, **kw: object) -> object:
        if str(self_p) == "/proc/meminfo":
            return io.StringIO("MemAvailable: 32000000 kB\n")
        return orig_open(self_p, *a, **kw)  # type: ignore[arg-type]

    with mock.patch.object(pathlib.Path, "open", new=_meminfo_high):
        kind_planner_train_cli._maybe_preload_train_pool(
            full_pool,
            use_stems48=False,
            use_accomp_hpss48=True,
            use_spectral48_44k=True,
        )

    # Validation guard for chart_rate_weight < 0 (678).
    exp = s2_cfg.SelectionExperimentConfig(
        dataset=s2_cfg.SelectionDatasetConfig(
            training_index_path="data/final_data/training_index.json",
            data_root="data/final_data",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
        ),
        model=s2_cfg.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_ITGPT),
        run=s2_cfg.SelectionRunConfig(),
    )
    base_cfg = tmp_path / "base_aux.json"
    base_cfg.write_text(json.dumps(exp.as_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="chart_rate_weight"):
        kind_planner_train_cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(tmp_path / "bad_cr"),
                "--chart_rate_weight",
                "-0.1",
            ]
        )

    # R-Drop with only accomp_hpss48 and only spectral48_44k (444->446, 446->448),
    # plus non-R-Drop with both + chart_rate_weight > 0 (528-533, 568).
    for tag, extra_flags in (
        ("rdrop_hp", ["--use_accomp_hpss48", "--rdrop_weight", "0.2"]),
        ("rdrop_sp", ["--use_spectral48_44k", "--rdrop_weight", "0.2"]),
        ("plain_hp", ["--use_accomp_hpss48", "--rdrop_weight", "0.0"]),
        ("plain_sp", ["--use_spectral48_44k", "--rdrop_weight", "0.0"]),
        (
            "plain_both_cr",
            [
                "--use_accomp_hpss48",
                "--use_spectral48_44k",
                "--use_chart_rate_head",
                "--chart_rate_weight",
                "0.2",
                "--rdrop_weight",
                "0.0",
            ],
        ),
    ):
        with (
            mock.patch.object(
                s2_loader, "load_selection_split", return_value=[], autospec=True
            ),
            mock.patch.object(
                kpf, "build_or_load_chart_pool", return_value=full_pool, autospec=True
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
                    str(tmp_path / tag),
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
                    "--device",
                    "cpu",
                    *extra_flags,
                ]
            )
        assert rc == 0
