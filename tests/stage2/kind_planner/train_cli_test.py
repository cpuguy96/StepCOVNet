from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config as s2_cfg
from stepcovnet.stage2 import constants
from stepcovnet.stage2 import kind_planner as kp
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


def test_resolve_grad_accum_and_vram_autocap(capsys: object) -> None:
    import types

    import pytest

    with pytest.raises(ValueError, match="batch_size"):
        kind_planner_train_cli._resolve_grad_accum(0, 1, torch.device("cpu"))
    with pytest.raises(ValueError, match="grad_accum"):
        kind_planner_train_cli._resolve_grad_accum(8, 0, torch.device("cpu"))

    assert kind_planner_train_cli._resolve_grad_accum(16, 1, torch.device("cpu")) == (
        1,
        16,
    )
    assert kind_planner_train_cli._resolve_grad_accum(
        4, 1, torch.device("cuda", 0)
    ) == (
        1,
        4,
    )

    props_8g = types.SimpleNamespace(total_memory=8 * (1024**3))
    props_24g = types.SimpleNamespace(total_memory=24 * (1024**3))
    with mock.patch.object(
        torch.cuda, "get_device_properties", return_value=props_8g, autospec=True
    ):
        assert kind_planner_train_cli._resolve_grad_accum(
            16, 1, torch.device("cuda", 0)
        ) == (4, 4)
        assert kind_planner_train_cli._resolve_grad_accum(
            10, 1, torch.device("cuda", 0)
        ) == (3, 4)
        # R-Drop doubles forward batch inside model.py; <=10 GiB cap halves micro_bs 4 -> 2.
        assert kind_planner_train_cli._resolve_grad_accum(
            16, 1, torch.device("cuda", 0), rdrop_weight=0.3
        ) == (8, 2)
        assert kind_planner_train_cli._resolve_grad_accum(
            16, 4, torch.device("cuda", 0), rdrop_weight=0.3
        ) == (8, 2)
        assert kind_planner_train_cli._resolve_grad_accum(
            4, 1, torch.device("cuda", 0), rdrop_weight=0.3
        ) == (2, 2)
        assert kind_planner_train_cli._resolve_grad_accum(
            2, 1, torch.device("cuda", 0), rdrop_weight=0.3
        ) == (1, 2)
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "VRAM auto-cap" in out
    assert "grad_accum 1 -> 4" in out
    assert "grad_accum 1 -> 8" in out
    assert "rdrop_weight=0.3" in out
    assert "effective_bs=16" in out

    with mock.patch.object(
        torch.cuda, "get_device_properties", return_value=props_24g, autospec=True
    ):
        assert kind_planner_train_cli._resolve_grad_accum(
            16, 1, torch.device("cuda", 0)
        ) == (1, 16)
        assert kind_planner_train_cli._resolve_grad_accum(
            16, 1, torch.device("cuda", 0), rdrop_weight=0.3
        ) == (1, 16)


def test_grad_accum_exact_math_parity_and_cli(tmp_path: pathlib.Path) -> None:
    import types

    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    bsz, t_pad = 5, 10
    lengths = [10, 7, 5, 8, 4]
    valid = torch.zeros((bsz, t_pad), dtype=torch.bool)
    kind = torch.full((bsz, t_pad), -100, dtype=torch.int64)
    hact = torch.zeros((bsz, t_pad), dtype=torch.float32)
    is_jmp = torch.zeros((bsz, t_pad), dtype=torch.float32)
    for i, ln in enumerate(lengths):
        valid[i, :ln] = True
        kind[i, :ln] = torch.from_numpy(rng.integers(0, 4, size=ln, dtype=np.int64))
        hact[i, :ln] = torch.from_numpy((rng.random(ln) > 0.7).astype(np.float32))
        is_jmp[i, :ln] = torch.from_numpy((rng.random(ln) > 0.6).astype(np.float32))
    rhythm = torch.from_numpy(
        rng.normal(size=(bsz, t_pad, kpf.RHYTHM_FEATURE_DIM)).astype(np.float32)
    )
    rhythm[:, :, 4] = 0.5
    rhythm[:, :, 5] = 0.05
    rhythm[:, :, 10] = 0.95
    muq = torch.from_numpy(
        rng.normal(size=(bsz, t_pad, kpf.MUQ_POOLED_DIM)).astype(np.float32)
    )
    batch = {
        "rhythm": rhythm,
        "muq": muq,
        "kind": kind,
        "hold_active": hact,
        "is_jump": is_jmp,
        "valid_mask": valid,
    }
    cfg = kp.KindPlannerConfig(
        d_model=16,
        n_heads=4,
        n_layers=1,
        dropout=0.0,
        audio_dropout=0.0,
        use_stems48=False,
        use_chart_rate_head=True,
    )
    dev = torch.device("cpu")
    for rdrop_w, se_w, db_w in ((0.0, 0.0, 0.0), (0.3, 0.5, 0.5)):
        model_full = kp.BidirectionalNoteKindPlanner(cfg).to(dev)
        model_acc = kp.BidirectionalNoteKindPlanner(cfg).to(dev)
        model_acc.load_state_dict(model_full.state_dict())
        model_full.train()
        model_acc.train()

        full_loss, full_ce = kind_planner_train_cli._compute_batch_loss(
            model_full,
            batch,
            device=dev,
            use_stems48=False,
            amp_dtype=torch.float32,
            rdrop_weight=rdrop_w,
            hact_weight=0.4,
            jump_weight=0.2,
            chart_rate_weight=0.3,
            stream_entry_jump_weight=se_w,
            downbeat_jump_weight=db_w,
        )
        full_loss.backward()

        norms, tok_w_all = kind_planner_train_cli._prepare_batch_loss_norms(
            batch,
            stream_entry_jump_weight=se_w,
            downbeat_jump_weight=db_w,
        )
        acc_loss_val = 0.0
        acc_ce_val = 0.0
        for s, e in ((0, 2), (2, 4), (4, 5)):
            mb = {k: v[s:e] for k, v in batch.items()}
            mtw = tok_w_all[s:e] if tok_w_all is not None else None
            ml, mc = kind_planner_train_cli._compute_batch_loss(
                model_acc,
                mb,
                device=dev,
                use_stems48=False,
                amp_dtype=torch.float32,
                rdrop_weight=rdrop_w,
                hact_weight=0.4,
                jump_weight=0.2,
                chart_rate_weight=0.3,
                stream_entry_jump_weight=se_w,
                downbeat_jump_weight=db_w,
                loss_norms=norms,
                tok_w_override=mtw,
            )
            ml.backward()
            acc_loss_val += float(ml.item())
            acc_ce_val += float(mc.item())

        assert abs(acc_loss_val - float(full_loss.item())) < 1e-5
        assert abs(acc_ce_val - float(full_ce.item())) < 1e-5
        for (name, p_full), (_, p_acc) in zip(
            model_full.named_parameters(), model_acc.named_parameters(), strict=True
        ):
            assert p_full.grad is not None and p_acc.grad is not None, name
            torch.testing.assert_close(p_acc.grad, p_full.grad, atol=1e-5, rtol=1e-5)

    # CLI end-to-end: explicit --grad_accum 2 with jump weights (slices both batch and tok_w).
    exp = s2_cfg.SelectionExperimentConfig(
        dataset=s2_cfg.SelectionDatasetConfig(
            training_index_path="data/final_data/training_index.json",
            data_root="data/final_data",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
        ),
        model=s2_cfg.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_ITGPT),
        run=s2_cfg.SelectionRunConfig(),
    )
    base_cfg = tmp_path / "base_ga.json"
    base_cfg.write_text(json.dumps(exp.as_dict()), encoding="utf-8")
    pool4 = _write_tiny_pool(tmp_path / "pool4", n_charts=4, length=8)
    out_ga = tmp_path / "out_ga"
    with (
        mock.patch.object(
            s2_loader, "load_selection_split", return_value=[], autospec=True
        ),
        mock.patch.object(
            kpf, "build_or_load_chart_pool", return_value=pool4, autospec=True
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
                str(out_ga),
                "--d_model",
                "16",
                "--n_heads",
                "4",
                "--n_layers",
                "1",
                "--epochs",
                "1",
                "--batch_size",
                "4",
                "--grad_accum",
                "2",
                "--stream_entry_jump_weight",
                "0.5",
                "--rdrop_weight",
                "0.0",
                "--device",
                "cpu",
            ]
        )
    assert rc == 0
    saved_cfg = json.loads((out_ga / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["args"]["grad_accum"] == 2

    # CLI end-to-end: 8 GiB CUDA auto-raises grad_accum 1 -> 4 for batch_size=16.
    out_cap = tmp_path / "out_cap"
    orig_device = torch.device
    orig_to_m = torch.nn.Module.to
    orig_to_t = torch.Tensor.to
    orig_zeros = torch.zeros
    orig_eval_pool = kind_planner_train_cli.evaluate_pool
    orig_load = torch.load
    orig_matmul_tf32 = getattr(torch.backends.cuda.matmul, "allow_tf32", False)
    orig_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    props_8g = types.SimpleNamespace(total_memory=8 * (1024**3))

    def _cpu_m_to(self_m: torch.nn.Module, *a: object, **kw: object) -> torch.nn.Module:
        na = tuple(
            orig_device("cpu")
            if isinstance(x, torch.device) and x.type == "cuda"
            else x
            for x in a
        )
        nkw = {
            k: (
                orig_device("cpu")
                if isinstance(v, torch.device) and v.type == "cuda"
                else v
            )
            for k, v in kw.items()
        }
        return orig_to_m(self_m, *na, **nkw)  # type: ignore[arg-type]

    def _cpu_t_to(self_t: torch.Tensor, *a: object, **kw: object) -> torch.Tensor:
        na = tuple(
            orig_device("cpu")
            if isinstance(x, torch.device) and x.type == "cuda"
            else x
            for x in a
        )
        nkw = {
            k: (
                orig_device("cpu")
                if isinstance(v, torch.device) and v.type == "cuda"
                else v
            )
            for k, v in kw.items()
        }
        return orig_to_t(self_t, *na, **nkw)  # type: ignore[arg-type]

    def _cpu_zeros(*a: object, **kw: object) -> torch.Tensor:
        dev_arg = kw.get("device")
        if isinstance(dev_arg, torch.device) and dev_arg.type == "cuda":
            kw["device"] = orig_device("cpu")
        return orig_zeros(*a, **kw)  # type: ignore[arg-type]

    def _cpu_eval(*a: object, **kw: object) -> dict[str, dict[str, float]]:
        kw["device"] = orig_device("cpu")
        return orig_eval_pool(*a, **kw)  # type: ignore[arg-type]

    try:
        with (
            mock.patch.object(
                s2_loader, "load_selection_split", return_value=[], autospec=True
            ),
            mock.patch.object(
                kpf, "build_or_load_chart_pool", return_value=pool4, autospec=True
            ),
            mock.patch.object(
                kind_planner_train_cli,
                "evaluate_pool",
                side_effect=_cpu_eval,
                autospec=True,
            ),
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(torch.cuda, "manual_seed_all", autospec=True),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(8, 0), autospec=True
            ),
            mock.patch.object(
                torch.cuda, "get_device_name", return_value="RTX_2080", autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=props_8g,
                autospec=True,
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
            mock.patch.object(torch.nn.Module, "to", new=_cpu_m_to),
            mock.patch.object(torch.Tensor, "to", new=_cpu_t_to),
            mock.patch.object(torch, "zeros", new=_cpu_zeros),
            mock.patch.object(torch.Tensor, "pin_memory", new=lambda self_t: self_t),
        ):
            rc_cap = kind_planner_train_cli.main(
                [
                    "--base_config",
                    str(base_cfg),
                    "--output_dir",
                    str(out_cap),
                    "--d_model",
                    "16",
                    "--n_heads",
                    "4",
                    "--n_layers",
                    "1",
                    "--epochs",
                    "1",
                    "--batch_size",
                    "16",
                    "--grad_accum",
                    "1",
                    "--rdrop_weight",
                    "0.3",
                    "--device",
                    "cuda",
                ]
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
    assert rc_cap == 0
    cap_cfg = json.loads((out_cap / "config.json").read_text(encoding="utf-8"))
    assert cap_cfg["args"]["grad_accum"] == 8


def test_kind_planner_compile_aot_eager_dynamic_hpss88_and_cli(
    tmp_path: pathlib.Path,
) -> None:
    torch.manual_seed(11)
    r_dim = kpf.rhythm_feature_dim(True)
    cfg = kp.KindPlannerConfig(
        d_model=16,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        audio_dropout=0.0,
        use_stems48=True,
        use_accomp_hpss48=True,
        use_spectral48_44k=True,
        use_chart_rate_head=True,
        use_pack_invariant_rhythm=True,
        rhythm_dim=r_dim,
        causal=False,
    )
    model_c = kp.BidirectionalNoteKindPlanner(cfg).train()
    model_e = kp.BidirectionalNoteKindPlanner(cfg).train()
    model_e.load_state_dict(model_c.state_dict())

    def _make_batch(bsz: int, seq_len: int) -> dict[str, torch.Tensor]:
        valid = torch.ones((bsz, seq_len), dtype=torch.bool)
        valid[:, -min(2, seq_len) :] = False
        kind = torch.randint(0, 4, (bsz, seq_len))
        kind[~valid] = -100
        rhythm = torch.randn(bsz, seq_len, r_dim)
        rhythm[:, :, 4] = 0.5
        rhythm[:, :, 5] = 0.05
        rhythm[:, :, 10] = 0.95
        return {
            "rhythm": rhythm,
            "muq": torch.randn(bsz, seq_len, cfg.muq_dim),
            "stems": torch.randn(bsz, seq_len, cfg.stems_dim),
            "accomp_hpss": torch.randn(bsz, seq_len, cfg.accomp_hpss_dim),
            "spectral": torch.randn(bsz, seq_len, cfg.spectral_dim),
            "valid_mask": valid,
            "kind": kind,
            "hold_active": torch.randint(0, 2, (bsz, seq_len)).float(),
            "is_jump": torch.randint(0, 2, (bsz, seq_len)).float(),
        }

    b0 = _make_batch(4, 16)
    try:
        exp_res = torch._dynamo.explain(model_c)(
            torch.cat([b0["rhythm"], b0["rhythm"]], dim=0),
            torch.cat([b0["muq"], b0["muq"]], dim=0),
            valid_mask=torch.cat([b0["valid_mask"], b0["valid_mask"]], dim=0),
            stems=torch.cat([b0["stems"], b0["stems"]], dim=0),
            accomp_hpss=torch.cat([b0["accomp_hpss"], b0["accomp_hpss"]], dim=0),
            spectral=torch.cat([b0["spectral"], b0["spectral"]], dim=0),
        )
        assert exp_res.graph_count == 1
        assert exp_res.graph_break_count == 0
        assert exp_res.break_reasons == []

        torch._dynamo.reset()
        compiled = torch.compile(
            model_c, backend="aot_eager", dynamic=True, fullgraph=True
        )
        dev = torch.device("cpu")
        for bsz, seq_len in ((4, 16), (4, 32), (2, 24), (3, 12)):
            batch = _make_batch(bsz, seq_len)
            norms, tok_w = kind_planner_train_cli._prepare_batch_loss_norms(
                batch,
                stream_entry_jump_weight=0.5,
                downbeat_jump_weight=0.5,
            )
            model_c.zero_grad(set_to_none=True)
            model_e.zero_grad(set_to_none=True)
            c_loss_sum = 0.0
            e_loss_sum = 0.0
            micro_bs = max(1, (bsz + 3) // 4)
            for ms in range(0, bsz, micro_bs):
                me = min(ms + micro_bs, bsz)
                mb = {k: v[ms:me] for k, v in batch.items()}
                mtw = tok_w[ms:me] if tok_w is not None else None
                lc, _ = kind_planner_train_cli._compute_batch_loss(
                    compiled,
                    mb,
                    device=dev,
                    use_stems48=True,
                    use_accomp_hpss48=True,
                    use_spectral48_44k=True,
                    amp_dtype=torch.float32,
                    rdrop_weight=0.3,
                    hact_weight=0.4,
                    jump_weight=0.2,
                    chart_rate_weight=0.25,
                    stream_entry_jump_weight=0.5,
                    downbeat_jump_weight=0.5,
                    loss_norms=norms,
                    tok_w_override=mtw,
                )
                lc.backward()
                le, _ = kind_planner_train_cli._compute_batch_loss(
                    model_e,
                    mb,
                    device=dev,
                    use_stems48=True,
                    use_accomp_hpss48=True,
                    use_spectral48_44k=True,
                    amp_dtype=torch.float32,
                    rdrop_weight=0.3,
                    hact_weight=0.4,
                    jump_weight=0.2,
                    chart_rate_weight=0.25,
                    stream_entry_jump_weight=0.5,
                    downbeat_jump_weight=0.5,
                    loss_norms=norms,
                    tok_w_override=mtw,
                )
                le.backward()
                c_loss_sum += float(lc.item())
                e_loss_sum += float(le.item())
            assert abs(c_loss_sum - e_loss_sum) < 1e-5
            for (name, pc), (_, pe) in zip(
                model_c.named_parameters(), model_e.named_parameters(), strict=True
            ):
                assert pc.grad is not None and pe.grad is not None, name
                torch.testing.assert_close(pc.grad, pe.grad, atol=1e-5, rtol=1e-5)

        # CLI end-to-end: --compile wraps model with dynamic=True on CUDA path.
        import types

        exp = s2_cfg.SelectionExperimentConfig(
            dataset=s2_cfg.SelectionDatasetConfig(
                training_index_path="data/final_data/training_index.json",
                data_root="data/final_data",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
            ),
            model=s2_cfg.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_ITGPT),
            run=s2_cfg.SelectionRunConfig(),
        )
        base_cfg = tmp_path / "base_compile.json"
        base_cfg.write_text(json.dumps(exp.as_dict()), encoding="utf-8")
        pool_dir = tmp_path / "pool_compile"
        pool_dir.mkdir()
        n_charts, length = 4, 8
        total = n_charts * length
        (pool_dir / "meta.json").write_text(
            json.dumps(
                {
                    "charts": [
                        {
                            "offset": i * length,
                            "length": length,
                            "audio_path": f"c{i}.ogg",
                            "difficulty": "hard",
                            "suite": "allpad" if i % 2 == 0 else "id_mg",
                        }
                        for i in range(n_charts)
                    ]
                }
            ),
            encoding="utf-8",
        )
        np.save(
            pool_dir / "rhythm.npy",
            np.zeros((total, r_dim), dtype=np.float32),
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
        np.save(
            pool_dir / "accomp_hpss.npy",
            np.zeros((total, kpf.ACCOMP_HPSS_POOLED_DIM), dtype=np.float16),
        )
        np.save(
            pool_dir / "spectral.npy",
            np.zeros((total, kpf.SPECTRAL48_44K_POOLED_DIM), dtype=np.float16),
        )
        np.save(pool_dir / "kind.npy", np.zeros((total,), dtype=np.int8))
        np.save(pool_dir / "hold_active.npy", np.zeros((total,), dtype=np.float32))
        np.save(pool_dir / "is_jump.npy", np.zeros((total,), dtype=np.float32))
        pool = kpf.Stage2AChartPool(pool_dir)
        out_dir = tmp_path / "out_compile"
        compile_calls: list[dict[str, object]] = []
        orig_compile = torch.compile
        orig_device = torch.device
        orig_to_m = torch.nn.Module.to
        orig_to_t = torch.Tensor.to
        orig_zeros = torch.zeros
        orig_eval_pool = kind_planner_train_cli.evaluate_pool
        orig_load = torch.load
        orig_autocast = torch.amp.autocast
        orig_matmul_tf32 = getattr(torch.backends.cuda.matmul, "allow_tf32", False)
        orig_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        props_24g = types.SimpleNamespace(total_memory=24 * (1024**3))

        def _spy_compile(fn: object, *a: object, **kw: object) -> object:
            compile_calls.append(dict(kw))
            return orig_compile(fn, backend="aot_eager", **kw)  # type: ignore[call-overload]

        def _cpu_m_to(
            self_m: torch.nn.Module, *a: object, **kw: object
        ) -> torch.nn.Module:
            na = tuple(
                orig_device("cpu")
                if isinstance(x, torch.device) and x.type == "cuda"
                else x
                for x in a
            )
            nkw = {
                k: (
                    orig_device("cpu")
                    if isinstance(v, torch.device) and v.type == "cuda"
                    else v
                )
                for k, v in kw.items()
            }
            return orig_to_m(self_m, *na, **nkw)  # type: ignore[arg-type]

        def _cpu_t_to(self_t: torch.Tensor, *a: object, **kw: object) -> torch.Tensor:
            na = tuple(
                orig_device("cpu")
                if isinstance(x, torch.device) and x.type == "cuda"
                else x
                for x in a
            )
            nkw = {
                k: (
                    orig_device("cpu")
                    if isinstance(v, torch.device) and v.type == "cuda"
                    else v
                )
                for k, v in kw.items()
            }
            return orig_to_t(self_t, *na, **nkw)  # type: ignore[arg-type]

        def _cpu_zeros(*a: object, **kw: object) -> torch.Tensor:
            dev_arg = kw.get("device")
            if isinstance(dev_arg, torch.device) and dev_arg.type == "cuda":
                kw["device"] = orig_device("cpu")
            return orig_zeros(*a, **kw)  # type: ignore[arg-type]

        def _cpu_eval(*a: object, **kw: object) -> dict[str, dict[str, float]]:
            kw["device"] = orig_device("cpu")
            return orig_eval_pool(*a, **kw)  # type: ignore[arg-type]

        def _cpu_autocast(device_type: str, *a: object, **kw: object) -> object:
            return orig_autocast(  # type: ignore[misc]
                "cpu" if device_type == "cuda" else device_type, *a, **kw
            )

        import contextlib

        torch._dynamo.reset()
        try:
            patches = (
                mock.patch.object(
                    s2_loader, "load_selection_split", return_value=[], autospec=True
                ),
                mock.patch.object(
                    kpf, "build_or_load_chart_pool", return_value=pool, autospec=True
                ),
                mock.patch.object(
                    kind_planner_train_cli,
                    "evaluate_pool",
                    side_effect=_cpu_eval,
                    autospec=True,
                ),
                mock.patch.object(
                    torch.amp, "autocast", side_effect=_cpu_autocast, autospec=True
                ),
                mock.patch.object(
                    torch, "compile", side_effect=_spy_compile, autospec=True
                ),
                mock.patch.object(
                    torch.cuda, "is_available", return_value=True, autospec=True
                ),
                mock.patch.object(
                    torch.cuda,
                    "get_rng_state",
                    return_value=torch.zeros(1, dtype=torch.uint8),
                    autospec=True,
                ),
                mock.patch.object(torch.cuda, "set_rng_state", autospec=True),
                mock.patch.object(
                    torch.cuda,
                    "is_current_stream_capturing",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(torch.cuda, "manual_seed_all", autospec=True),
                mock.patch.object(
                    torch.cuda,
                    "get_device_capability",
                    return_value=(8, 0),
                    autospec=True,
                ),
                mock.patch.object(
                    torch.cuda,
                    "get_device_name",
                    return_value="RTX_2080",
                    autospec=True,
                ),
                mock.patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=props_24g,
                    autospec=True,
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
                mock.patch.object(torch.nn.Module, "to", new=_cpu_m_to),
                mock.patch.object(torch.Tensor, "to", new=_cpu_t_to),
                mock.patch.object(torch, "zeros", new=_cpu_zeros),
                mock.patch.object(
                    torch.Tensor, "pin_memory", new=lambda self_t: self_t
                ),
            )
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                rc = kind_planner_train_cli.main(
                    [
                        "--base_config",
                        str(base_cfg),
                        "--output_dir",
                        str(out_dir),
                        "--use_stems48",
                        "--use_accomp_hpss48",
                        "--use_spectral48_44k",
                        "--use_chart_rate_head",
                        "--use_pack_invariant_rhythm",
                        "--d_model",
                        "16",
                        "--n_heads",
                        "4",
                        "--n_layers",
                        "1",
                        "--epochs",
                        "1",
                        "--batch_size",
                        "4",
                        "--grad_accum",
                        "4",
                        "--rdrop_weight",
                        "0.3",
                        "--chart_rate_weight",
                        "0.25",
                        "--device",
                        "cuda",
                        "--compile",
                    ]
                )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32
            torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
        assert rc == 0
        assert compile_calls == [{"dynamic": True}]
        saved = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        assert saved["args"]["compile"] is True
        assert saved["args"]["grad_accum"] == 4
    finally:
        torch._dynamo.reset()


def test_kind_planner_early_stopping_validation_warmup_and_best_ema_eval(
    tmp_path: pathlib.Path, capsys: object
) -> None:
    import pytest

    exp = s2_cfg.SelectionExperimentConfig(
        dataset=s2_cfg.SelectionDatasetConfig(
            training_index_path="data/final_data/training_index.json",
            data_root="data/final_data",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
        ),
        model=s2_cfg.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_ITGPT),
        run=s2_cfg.SelectionRunConfig(),
    )
    base_cfg = tmp_path / "base_es.json"
    base_cfg.write_text(json.dumps(exp.as_dict()), encoding="utf-8")

    # Input validation guards.
    with pytest.raises(ValueError, match="early_stopping_patience"):
        kind_planner_train_cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(tmp_path / "bad_p"),
                "--early_stopping_patience",
                "-1",
            ]
        )
    for bad_delta in ("-0.01", "nan"):
        with pytest.raises(ValueError, match="early_stopping_min_delta"):
            kind_planner_train_cli.main(
                [
                    "--base_config",
                    str(base_cfg),
                    "--output_dir",
                    str(tmp_path / "bad_d"),
                    "--early_stopping_min_delta",
                    bad_delta,
                ]
            )
    with pytest.raises(ValueError, match="early_stopping_min_epochs"):
        kind_planner_train_cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(tmp_path / "bad_me"),
                "--early_stopping_min_epochs",
                "-1",
            ]
        )

    pool = _write_tiny_pool(tmp_path / "es_pool")
    real_eval = kind_planner_train_cli.evaluate_pool

    # Case 1: Best at ep 3 (past warmup=1), patience=2 -> stops at exact ep 5, evaluates best_ema.pt from ep 3.
    # Also includes a tiny dip of 1e-4 (< min_delta=5e-4) to prove min_delta does not reset patience.
    seq_nll = [0.50, 0.40, 0.30, 0.2999, 0.35, 0.36, 0.37, 0.38]
    call_idx = {"n": 0}

    def _scripted_eval(*args: object, **kwargs: object) -> dict[str, dict[str, float]]:
        res = real_eval(*args, **kwargs)  # type: ignore[arg-type]
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx < len(seq_nll):
            val = seq_nll[idx]
            for key in res:
                res[key]["nll"] = val
        return res

    out_es = tmp_path / "out_es"
    planner_cfg = tmp_path / "es_planner.json"
    planner_cfg.write_text(
        json.dumps(
            {
                "d_model": 16,
                "n_heads": 4,
                "n_layers": 1,
                "epochs": 8,
                "batch_size": 2,
                "warmup_epochs": 1,
                "early_stopping_patience": 2,
                "early_stopping_min_delta": 5e-4,
                "rdrop_weight": 0.0,
                "device": "cpu",
            }
        ),
        encoding="utf-8",
    )
    with (
        mock.patch.object(
            s2_loader, "load_selection_split", return_value=[], autospec=True
        ),
        mock.patch.object(
            kpf, "build_or_load_chart_pool", return_value=pool, autospec=True
        ),
        mock.patch.object(
            kind_planner_train_cli,
            "evaluate_pool",
            side_effect=_scripted_eval,
            autospec=True,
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
                str(out_es),
            ]
        )
    assert rc == 0
    out_txt = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "[early-stop] stopping at ep 005/008" in out_txt
    assert "best_ep=4" in out_txt
    metrics = json.loads((out_es / "val_metrics.json").read_text(encoding="utf-8"))
    assert metrics["early_stopped"] is True
    assert metrics["stopped_epoch"] == 5
    # best_ema.pt saved on ep 4 (strictly lower 0.2999 < 0.30) and reloaded for final eval (5 train + 2 final evals = 7).
    assert metrics["best_epoch"] == 4
    assert call_idx["n"] == 7

    # Case 2: Warmup protection — worsening every epoch during warmup=2, patience=1 stops at ep 3 (NOT ep 2).
    warm_nll = [0.40, 0.50, 0.60, 0.70]
    call_w = {"n": 0}

    def _worsening_eval(*args: object, **kwargs: object) -> dict[str, dict[str, float]]:
        res = real_eval(*args, **kwargs)  # type: ignore[arg-type]
        idx = call_w["n"]
        call_w["n"] += 1
        if idx < len(warm_nll):
            for key in res:
                res[key]["nll"] = warm_nll[idx]
        return res

    out_w = tmp_path / "out_es_warm"
    with (
        mock.patch.object(
            s2_loader, "load_selection_split", return_value=[], autospec=True
        ),
        mock.patch.object(
            kpf, "build_or_load_chart_pool", return_value=pool, autospec=True
        ),
        mock.patch.object(
            kind_planner_train_cli,
            "evaluate_pool",
            side_effect=_worsening_eval,
            autospec=True,
        ),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
    ):
        rc_w = kind_planner_train_cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(out_w),
                "--d_model",
                "16",
                "--n_heads",
                "4",
                "--n_layers",
                "1",
                "--epochs",
                "6",
                "--batch_size",
                "2",
                "--warmup_epochs",
                "2",
                "--early_stop_patience",
                "1",
                "--early_stopping_min_epochs",
                "4",
                "--rdrop_weight",
                "0.0",
                "--device",
                "cpu",
            ]
        )
    assert rc_w == 0
    w_txt = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "[early-stop] stopping at ep 004/006" in w_txt
    w_metrics = json.loads((out_w / "val_metrics.json").read_text(encoding="utf-8"))
    assert w_metrics["best_epoch"] == 1
    assert w_metrics["stopped_epoch"] == 4
    assert w_metrics["early_stopped"] is True

    # Case 3: Explicit CLI overrides JSON (--config has patience=1, CLI sets patience=0).
    out_ov = tmp_path / "out_es_override"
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
        rc_ov = kind_planner_train_cli.main(
            [
                "--config",
                str(planner_cfg),
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(out_ov),
                "--epochs",
                "3",
                "--lr",
                "0.0",
                "--early_stopping_patience",
                "0",
            ]
        )
    assert rc_ov == 0
    ov_metrics = json.loads((out_ov / "val_metrics.json").read_text(encoding="utf-8"))
    assert ov_metrics["early_stopped"] is False
    assert ov_metrics["stopped_epoch"] == 3

    # Case 4: Unmocked real evaluate_pool plateau run (lr=0.0) stops at exact ep 1 + 2 = 3.
    out_real = tmp_path / "out_es_real"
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
        rc_real = kind_planner_train_cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(out_real),
                "--d_model",
                "16",
                "--n_heads",
                "4",
                "--n_layers",
                "1",
                "--epochs",
                "6",
                "--batch_size",
                "2",
                "--warmup_epochs",
                "1",
                "--early_stopping_patience",
                "2",
                "--early_stopping_min_delta",
                "5e-4",
                "--lr",
                "0.0",
                "--rdrop_weight",
                "0.0",
                "--device",
                "cpu",
            ]
        )
    assert rc_real == 0
    real_metrics = json.loads(
        (out_real / "val_metrics.json").read_text(encoding="utf-8")
    )
    assert real_metrics["early_stopped"] is True
    assert 1 <= real_metrics["best_epoch"] <= 3
    assert real_metrics["stopped_epoch"] == 3


def test_stage2a_perf_helpers_song_sharding_and_batched_eval_parity(
    tmp_path: pathlib.Path,
) -> None:
    """Verify length-aware micro_bs, contiguous muq reads, IID sharding, and batched eval."""
    # 1. Length-aware constant-token micro-batch scaling.
    assert kind_planner_train_cli._resolve_length_aware_micro_bs(2, 16, 256) == 8
    assert kind_planner_train_cli._resolve_length_aware_micro_bs(2, 16, 512) == 8
    assert kind_planner_train_cli._resolve_length_aware_micro_bs(2, 16, 768) == 4
    assert kind_planner_train_cli._resolve_length_aware_micro_bs(2, 16, 1024) == 4
    assert kind_planner_train_cli._resolve_length_aware_micro_bs(2, 16, 1536) == 2
    assert kind_planner_train_cli._resolve_length_aware_micro_bs(16, 16, 256) == 16
    assert kind_planner_train_cli._resolve_length_aware_micro_bs(4, 3, 256) == 3

    # 2. Contiguous memmap gather, wide-span memmap fallback, empty slice, and in-RAM array
    # with deterministic non-zero arrays so index/offset bugs cannot pass vacuously.
    rng = np.random.default_rng(123)
    pool_dir = tmp_path / "perf_pool"
    pool = _write_tiny_pool(pool_dir, n_charts=6, length=12)
    nz_muq = rng.normal(size=pool.muq_unique.shape).astype(np.float16)
    np.save(pool_dir / "muq_unique.npy", nz_muq)
    nz_idx = (np.arange(pool.muq_row_idx.shape[0], dtype=np.int32) * 3) % nz_muq.shape[
        0
    ]
    np.save(pool_dir / "muq_row_idx.npy", nz_idx)
    pool = kpf.Stage2AChartPool(pool_dir)
    assert isinstance(pool.muq_unique, np.memmap)
    m_clustered = kind_planner_train_cli._read_muq_slice(pool, 3, 12)
    np.testing.assert_array_equal(m_clustered, nz_muq[nz_idx[3:12]])
    assert float(np.abs(m_clustered).sum()) > 0.0
    m_empty = kind_planner_train_cli._read_muq_slice(pool, 0, 0)
    assert m_empty.shape == (0, kpf.MUQ_POOLED_DIM)

    # Wide-span memmap fallback: rows spanning > max(4 * len, 256).
    wide_pool_dir = tmp_path / "wide_pool"
    _write_tiny_pool(wide_pool_dir, n_charts=1, length=300)
    wide_muq = rng.normal(size=(300, kpf.MUQ_POOLED_DIM)).astype(np.float16)
    np.save(wide_pool_dir / "muq_unique.npy", wide_muq)
    wide_pool = kpf.Stage2AChartPool(wide_pool_dir)
    wide_pool.muq_row_idx = np.array([2, 297], dtype=np.int32)
    m_wide = kind_planner_train_cli._read_muq_slice(wide_pool, 0, 2)
    np.testing.assert_array_equal(m_wide, wide_muq[np.array([2, 297])])
    # In-RAM ndarray path.
    wide_pool.muq_unique = np.array(wide_pool.muq_unique, copy=True)
    m_ram = kind_planner_train_cli._read_muq_slice(wide_pool, 0, 2)
    np.testing.assert_array_equal(m_ram, m_wide)

    # 3. Pool byte estimator across optional sidecars.
    base_bytes = kind_planner_train_cli._estimate_pool_bytes(pool, use_stems48=False)
    stems_bytes = kind_planner_train_cli._estimate_pool_bytes(pool, use_stems48=True)
    assert stems_bytes > base_bytes
    full_bytes = kind_planner_train_cli._estimate_pool_bytes(
        pool,
        use_stems48=True,
        use_accomp_hpss48=True,
        use_spectral48_44k=True,
    )
    assert full_bytes >= stems_bytes

    # 4. IID song-sharded batching keeps all difficulties of each song in one shard.
    pool.charts = [
        kpf.ChartMeta(
            offset=i * 12,
            length=12,
            audio_path=f"song_{i // 2}.ogg",
            difficulty="hard" if i % 2 == 0 else "challenge",
            suite="allpad" if i < 4 else "id_mg",
        )
        for i in range(6)
    ]
    sharded = kind_planner_train_cli._build_length_sorted_batches(
        pool,
        batch_size=2,
        rng=rng,
        max_shard_bytes=100,
        pool_bytes=300,
    )
    flat = [idx for b in sharded for idx in b]
    assert sorted(flat) == list(range(6))
    for b in sharded:
        assert len({pool.charts[idx].audio_path for idx in b}) == 1
    one_song_pool = _write_tiny_pool(tmp_path / "one_song", n_charts=4, length=10)
    one_song_pool.charts = [
        kpf.ChartMeta(
            offset=i * 10,
            length=10,
            audio_path="only_song.ogg",
            difficulty="hard",
            suite="allpad",
        )
        for i in range(4)
    ]
    fb_batches = kind_planner_train_cli._build_length_sorted_batches(
        one_song_pool,
        batch_size=2,
        rng=rng,
        max_shard_bytes=100,
        pool_bytes=500,
    )
    assert sorted(idx for b in fb_batches for idx in b) == [0, 1, 2, 3]

    # 5. Batched evaluate_pool matches serial B=1 on non-zero variable-length charts
    # (including accomp_hpss + spectral, causal=False/True, and mixed length=0 charts).
    var_dir = tmp_path / "var_eval_pool"
    var_pool = _write_tiny_pool(var_dir, n_charts=4, length=16)
    n_tot = var_pool.rhythm.shape[0]
    var_pool.rhythm = rng.normal(size=var_pool.rhythm.shape).astype(np.float32)
    var_pool.muq_unique = rng.normal(size=var_pool.muq_unique.shape).astype(np.float16)
    var_pool.muq_row_idx = (
        np.arange(n_tot, dtype=np.int32) * 3
    ) % var_pool.muq_unique.shape[0]
    var_pool.stems = rng.normal(size=var_pool.stems.shape).astype(np.float16)
    var_pool.accomp_hpss = rng.normal(size=(n_tot, kpf.ACCOMP_HPSS_POOLED_DIM)).astype(
        np.float16
    )
    var_pool.spectral = rng.normal(size=(n_tot, kpf.SPECTRAL48_44K_POOLED_DIM)).astype(
        np.float16
    )
    var_pool.kind = rng.integers(0, 4, size=n_tot, dtype=np.int8)
    var_pool.hold_active = rng.integers(0, 2, size=n_tot, dtype=np.uint8)
    var_pool.is_jump = (var_pool.kind == 1).astype(np.uint8)
    var_pool.charts = [
        kpf.ChartMeta(
            offset=0, length=5, audio_path="s0.ogg", difficulty="easy", suite="allpad"
        ),
        kpf.ChartMeta(
            offset=16, length=11, audio_path="s1.ogg", difficulty="hard", suite="allpad"
        ),
        kpf.ChartMeta(
            offset=32,
            length=16,
            audio_path="s2.ogg",
            difficulty="challenge",
            suite="id_mg",
        ),
        kpf.ChartMeta(
            offset=48, length=8, audio_path="s3.ogg", difficulty="medium", suite="id_mg"
        ),
        kpf.ChartMeta(
            offset=0,
            length=0,
            audio_path="empty.ogg",
            difficulty="easy",
            suite="allpad",
        ),
    ]
    model: kp.BidirectionalNoteKindPlanner | None = None
    for causal in (False, True):
        cfg = kp.KindPlannerConfig(
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
            audio_dropout=0.0,
            use_stems48=True,
            use_accomp_hpss48=True,
            use_spectral48_44k=True,
            use_chart_rate_head=True,
            causal=causal,
        )
        torch.manual_seed(7)
        model = kp.BidirectionalNoteKindPlanner(cfg).eval()
        m_serial = kind_planner_train_cli.evaluate_pool(
            model,
            var_pool,
            device=torch.device("cpu"),
            use_stems48=True,
            use_accomp_hpss48=True,
            use_spectral48_44k=True,
            amp_dtype=torch.float32,
            eval_batch_size=1,
        )
        m_batched = kind_planner_train_cli.evaluate_pool(
            model,
            var_pool,
            device=torch.device("cpu"),
            use_stems48=True,
            use_accomp_hpss48=True,
            use_spectral48_44k=True,
            amp_dtype=torch.float32,
            eval_batch_size=3,
            max_batched_len=12,
        )
        for suite in ("all", "allpad", "id_mg"):
            for key in (
                "nll",
                "kind_acc",
                "hold_start_f1",
                "hold_end_f1",
                "jump_f1",
                "chart_jmp_rate_mae",
                "chart_hs_rate_mae",
            ):
                assert abs(m_batched[suite][key] - m_serial[suite][key]) < 1e-5, (
                    f"causal={causal} mismatch on {suite}.{key}: "
                    f"{m_batched[suite][key]} vs {m_serial[suite][key]}"
                )

    assert model is not None
    empty_pool = _write_tiny_pool(tmp_path / "empty_eval_pool", n_charts=1, length=1)
    empty_pool.charts = [
        kpf.ChartMeta(
            offset=0,
            length=0,
            audio_path="empty.ogg",
            difficulty="easy",
            suite="allpad",
        )
    ]
    assert (
        kind_planner_train_cli.evaluate_pool(
            model,
            empty_pool,
            device=torch.device("cpu"),
            use_stems48=True,
            use_accomp_hpss48=True,
            use_spectral48_44k=True,
            amp_dtype=torch.float32,
            eval_batch_size=2,
        )
        == {}
    )

    # _read_muq_slice materializes a detached RAM copy on np.memmap (no shared view).
    np.save(tmp_path / "var_eval_pool" / "muq_unique.npy", var_pool.muq_unique)
    mm_pool = kpf.Stage2AChartPool(tmp_path / "var_eval_pool")
    assert isinstance(mm_pool.muq_unique, np.memmap)
    muq_slice = kind_planner_train_cli._read_muq_slice(mm_pool, 0, 8)
    assert not np.shares_memory(muq_slice, mm_pool.muq_unique)
    np.testing.assert_array_equal(
        muq_slice, mm_pool.muq_unique[mm_pool.muq_row_idx[0:8]]
    )

    # _resolve_eval_chunk_bs caps B * T^2 safely across 8 GiB, 15 GiB, and 24 GiB tiers.
    assert kind_planner_train_cli._resolve_eval_chunk_bs(16, 4096, None) == 16
    assert kind_planner_train_cli._resolve_eval_chunk_bs(16, 4096, 8.0) == 1
    assert kind_planner_train_cli._resolve_eval_chunk_bs(16, 1024, 8.0) == 2
    assert kind_planner_train_cli._resolve_eval_chunk_bs(16, 512, 8.0) == 8
    assert kind_planner_train_cli._resolve_eval_chunk_bs(16, 4096, 15.0) == 1
    assert kind_planner_train_cli._resolve_eval_chunk_bs(16, 2048, 15.0) == 2
    assert kind_planner_train_cli._resolve_eval_chunk_bs(16, 1024, 15.0) == 8
    assert kind_planner_train_cli._resolve_eval_chunk_bs(16, 4096, 24.0) == 2
    assert kind_planner_train_cli._resolve_eval_chunk_bs(16, 2048, 24.0) == 8

    # _build_eval_groups shrinks a mixed-length chunk when tail length exceeds VRAM budget.
    mixed_pool = _write_tiny_pool(tmp_path / "mixed_grp_pool", n_charts=4, length=1)
    mixed_pool.charts = [
        kpf.ChartMeta(
            offset=0, length=400, audio_path="a.ogg", difficulty="e", suite="allpad"
        ),
        kpf.ChartMeta(
            offset=0, length=500, audio_path="b.ogg", difficulty="e", suite="allpad"
        ),
        kpf.ChartMeta(
            offset=0, length=1200, audio_path="c.ogg", difficulty="e", suite="allpad"
        ),
        kpf.ChartMeta(
            offset=0, length=1400, audio_path="d.ogg", difficulty="e", suite="allpad"
        ),
    ]
    grps_8g = kind_planner_train_cli._build_eval_groups(
        mixed_pool, eval_batch_size=4, max_batched_len=4096, vram_gib=8.0
    )
    assert grps_8g == [[0, 1], [2], [3]]
    # Also exercise shrinking all the way down to len(grp) == 1.
    mixed_pool.charts = [
        kpf.ChartMeta(
            offset=0, length=500, audio_path="a.ogg", difficulty="e", suite="allpad"
        ),
        kpf.ChartMeta(
            offset=0, length=1500, audio_path="b.ogg", difficulty="e", suite="allpad"
        ),
    ]
    assert kind_planner_train_cli._build_eval_groups(
        mixed_pool, eval_batch_size=2, max_batched_len=4096, vram_gib=8.0
    ) == [[0], [1]]
    assert kind_planner_train_cli._query_cuda_vram_gib(torch.device("cpu")) is None
    import types

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=types.SimpleNamespace(total_memory=8 * (1024**3)),
            autospec=True,
        ),
    ):
        assert (
            kind_planner_train_cli._query_cuda_vram_gib(torch.device("cuda", 0)) == 8.0
        )
