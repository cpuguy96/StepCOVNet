from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import (
    aleatoric_kd_cache as cache,
)
from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    models,
    teacher_cache,
)


def _write_shard(
    path: pathlib.Path, *, key: tuple[str, str] = ("final_data/s1", "hard")
) -> None:
    probs = np.full((2, constants.N_ARROW_CLASSES), 1.0 / 256.0, dtype=np.float32)
    meta = {
        "format": "stepcovnet_teacher_kd_v1",
        "keys": [[key[0], key[1]]],
        "top_k": constants.N_ARROW_CLASSES,
        "n_classes": constants.N_ARROW_CLASSES,
        "temperature": 1.0,
        "blend_mode": "probs",
        "k4_tta": False,
    }
    np.savez(
        path,
        __meta__=np.array(json.dumps(meta)),
        prob_0=probs.astype(np.float16),
    )


def test_aleatoric_kd_cache_edge_cases(tmp_path: pathlib.Path) -> None:
    shard = tmp_path / "shard.npz"
    _write_shard(shard)

    # _build_meta_stacker_refiner requires dataset_config_path.
    with pytest.raises(ValueError, match="requires --dataset_config"):
        cache._build_meta_stacker_refiner(
            tmp_path / "ms.pt",
            dataset_config_path="",
            split="train",
            weights=[1.0],
            device="cpu",
        )

    import types

    # Missing chart metadata & wrong model count in refiner callback.
    fake_stacker = types.SimpleNamespace(
        alpha=torch.zeros(1),
        n_models=2,
        eval=lambda: None,
    )
    fake_stacker.eval = lambda: fake_stacker
    ch = datasets.SelectionChart(
        song_key="final_data/s1",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.array([0.0, 0.5], dtype=np.float64),
        beats=np.array([0.0, 1.0], dtype=np.float64),
        arrow_codes=np.array([1, 4], dtype=np.int64),
        delta_beat_prev=np.array([0.0, 1.0], dtype=np.float32),
        delta_beat_next=np.array([1.0, 0.0], dtype=np.float32),
        beat_phase=np.zeros(2, dtype=np.float32),
        hold_states=np.zeros((2, 4), dtype=np.float32),
        audio_path="",
    )
    ds_cfg_p = tmp_path / "ds.json"
    ds_cfg_p.write_text("{}", encoding="utf-8")
    exp_dummy = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path=str(tmp_path / "idx.json"),
            audio_feature_type="none",
        ),
        model=config.SelectionModelConfig(model_type="ddc_lstm", lstm_units=8),
        run=config.SelectionRunConfig(),
    )
    with (
        mock.patch.object(
            cache.ms_pkg,
            "load_meta_stacker_checkpoint",
            return_value=(fake_stacker, {}),
            autospec=True,
        ),
        mock.patch.object(
            config.SelectionExperimentConfig,
            "from_json",
            return_value=exp_dummy,
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[ch],
            autospec=True,
        ),
    ):
        refiner = cache._build_meta_stacker_refiner(
            tmp_path / "ms.pt",
            dataset_config_path=ds_cfg_p,
            split="train",
            weights=[1.0],
            device="cpu",
        )
    with pytest.raises(ValueError, match="missing"):
        refiner("final_data/other", "hard", np.zeros((2, 2, 256)), np.zeros((2, 256)))
    with pytest.raises(ValueError, match="expects 2 models"):
        refiner("final_data/s1", "hard", np.zeros((1, 2, 256)), np.zeros((2, 256)))

    # resolve_teacher_shard_path hashes referenced target files if present.
    target_idx = tmp_path / "idx.json"
    target_idx.write_text("{}", encoding="utf-8")
    ds_cfg_p.write_text(
        json.dumps({"dataset": {"training_index_path": "idx.json"}}), encoding="utf-8"
    )
    ckpt = tmp_path / "c.pt"
    ckpt.write_bytes(b"ckpt")
    sp = cache.resolve_teacher_shard_path(
        tmp_path, ckpt, split="train", k4_tta=False, dataset_config_path=ds_cfg_p
    )
    assert sp.suffix == ".npz"

    # _peek_teacher_aux_sig returns unknown tuple on failure.
    assert cache._peek_teacher_aux_sig(tmp_path / "missing.pt") == (
        "",
        "",
        -1,
        "",
        "",
        -1,
    )

    # _prefetch_selection_aux_disk_cache handles max_charts and exceptions.
    with (
        mock.patch.object(
            teacher_cache, "is_low_ram_host", return_value=False, autospec=True
        ),
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            return_value=(None, exp_dummy, {}),
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_selection_split", return_value=[ch, ch], autospec=True
        ),
    ):
        assert (
            cache._prefetch_selection_aux_disk_cache(ckpt, split="train", max_charts=1)
            is True
        )
    with (
        mock.patch.object(
            teacher_cache, "is_low_ram_host", return_value=False, autospec=True
        ),
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            side_effect=RuntimeError("boom"),
            autospec=True,
        ),
    ):
        assert cache._prefetch_selection_aux_disk_cache(ckpt, split="train") is False

    # _cache_or_reuse_teacher_shards drains pending prefetch future cleanly.
    c1 = tmp_path / "c1.pt"
    c2 = tmp_path / "c2.pt"
    torch.save(
        {
            "experiment": {
                "dataset": {
                    "mert_file_suffix": ".mert.npy",
                    "audio_radius": 1,
                    "audio_feature_type": "mert",
                    "training_index_path": "final_data/idx.json",
                },
                "model": {"model_type": "ddc_lstm"},
            }
        },
        c1,
    )
    torch.save(
        {
            "experiment": {
                "dataset": {
                    "mert_file_suffix": ".mert.npy",
                    "audio_radius": 2,
                    "audio_feature_type": "mert",
                    "training_index_path": "final_data/idx.json",
                },
                "model": {"model_type": "ddc_lstm"},
            }
        },
        c2,
    )
    with (
        mock.patch.object(
            cache, "validate_checkpoint_eff_ds", return_value=[], autospec=True
        ),
        mock.patch.object(
            teacher_cache,
            "is_low_ram_host",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            teacher_cache,
            "cache_selection_teacher_logits",
            side_effect=RuntimeError("stop"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="stop"),
    ):
        cache._cache_or_reuse_teacher_shards(
            [str(c1), str(c2)],
            shard_dir=tmp_path / "shards",
            split="train",
            k4_tta=False,
            dataset_config_path="",
            device="cpu",
            max_charts=None,
            batch_size=2,
            prefetch_next_aux=True,
            persistent=False,
        )

    # build_phase3_bundle_from_shards rejects empty shards.
    with pytest.raises(ValueError, match="non-empty"):
        cache.build_phase3_bundle_from_shards([], tmp_path / "empty.npz")

    # resolve_teacher_shard_path skips non-existent referenced index target.
    ds_cfg_p.write_text(
        json.dumps({"dataset": {"training_index_path": "does_not_exist.json"}}),
        encoding="utf-8",
    )
    sp_miss = cache.resolve_teacher_shard_path(
        tmp_path, ckpt, split="train", k4_tta=False, dataset_config_path=ds_cfg_p
    )
    assert sp_miss.suffix == ".npz"

    # build_phase3_bundle_from_shards with non-1.0 temperature works end-to-end.
    out_p = tmp_path / "bundle.npz"
    rep = cache.build_phase3_bundle_from_shards([shard], out_p, temperature=2.0)
    assert rep["n_charts"] == 1
    assert out_p.is_file()
