from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from stepcovnet.stage2 import aleatoric_kd_cache_guards as guards
from stepcovnet.stage2 import config


def test_guards_meta_collect_validate_and_shard_checks(tmp_path: pathlib.Path) -> None:
    # _collect_dataset_config_targets on non-dict returns [].
    assert guards._collect_dataset_config_targets("not_a_dict") == []

    # validate_checkpoint_eff_ds with override_ds when checkpoint metadata cannot be read.
    bad_ckpt = tmp_path / "bad.pt"
    bad_ckpt.write_bytes(b"not a zip")
    override = config.SelectionDatasetConfig(
        training_index_path=str(tmp_path / "idx.json"),
        data_root=str(tmp_path),
    )
    targets = guards.validate_checkpoint_eff_ds(bad_ckpt, override_ds=override)
    assert str(tmp_path / "idx.json") in targets

    # _validate_shard_metas error branches.
    good_meta = {
        "format": guards.TEACHER_KD_FORMAT,
        "keys": [["final_data/a", "hard"]],
        "top_k": 4,
        "n_classes": 256,
        "temperature": 1.0,
        "blend_mode": "probs",
        "k4_tta": False,
    }
    with pytest.raises(ValueError, match="missing valid 'keys'"):
        guards._validate_shard_metas([{**good_meta, "keys": "bad"}])
    with pytest.raises(ValueError, match="format must be"):
        guards._validate_shard_metas([{**good_meta, "format": "wrong"}])
    with pytest.raises(PermissionError, match="ood"):
        guards._validate_shard_metas(
            [{**good_meta, "manifest": "data/ood_multigenre/index.json"}]
        )
    with pytest.raises(ValueError, match="missing valid 'top_k'"):
        guards._validate_shard_metas([{**good_meta, "top_k": True}])
    with pytest.raises(ValueError, match="keys mismatch"):
        guards._validate_shard_metas(
            [good_meta, {**good_meta, "keys": [["final_data/b", "hard"]]}]
        )

    # _is_valid_teacher_shard edge branches.
    not_zip = tmp_path / "notzip.npz"
    not_zip.write_bytes(b"abc")
    assert guards._is_valid_teacher_shard(not_zip) is False

    no_meta = tmp_path / "nometa.npz"
    np.savez(no_meta, prob_0=np.zeros((1, 4), dtype=np.float16))
    assert guards._is_valid_teacher_shard(no_meta) is False

    bad_json = tmp_path / "badjson.npz"
    np.savez(bad_json, __meta__=np.array("{bad"))
    assert guards._is_valid_teacher_shard(bad_json) is False

    bad_fmt = tmp_path / "badfmt.npz"
    np.savez(bad_fmt, __meta__=np.array(json.dumps({"format": "wrong"})))
    assert guards._is_valid_teacher_shard(bad_fmt) is False

    bad_topk = tmp_path / "badtopk.npz"
    np.savez(
        bad_topk,
        __meta__=np.array(
            json.dumps(
                {
                    "format": guards.TEACHER_KD_FORMAT,
                    "keys": [["s", "h"]],
                    "top_k": False,
                }
            )
        ),
    )
    assert guards._is_valid_teacher_shard(bad_topk) is False

    missing_prob = tmp_path / "missing_prob.npz"
    np.savez(
        missing_prob,
        __meta__=np.array(
            json.dumps(
                {
                    "format": guards.TEACHER_KD_FORMAT,
                    "keys": [["s", "h"]],
                    "top_k": 4,
                    "n_classes": 256,
                }
            )
        ),
    )
    assert guards._is_valid_teacher_shard(missing_prob) is False

    ok_full = tmp_path / "ok_full.npz"
    np.savez(
        ok_full,
        __meta__=np.array(
            json.dumps(
                {
                    "format": guards.TEACHER_KD_FORMAT,
                    "keys": [["s", "h"]],
                    "top_k": 256,
                    "n_classes": 256,
                }
            )
        ),
        prob_0=np.zeros((1, 256), dtype=np.float16),
    )
    assert guards._is_valid_teacher_shard(ok_full) is True

    # Verify validate_checkpoint_eff_ds merges override_ds when metadata dict exists.
    import torch

    real_meta_ckpt = tmp_path / "real_meta.pt"
    torch.save(
        {"experiment": {"dataset": {"training_index_path": "old.json"}}}, real_meta_ckpt
    )
    merged_t = guards.validate_checkpoint_eff_ds(real_meta_ckpt, override_ds=override)
    assert str(tmp_path / "idx.json") in merged_t

    # Song-key firewall in _validate_shard_metas allows ID titles and blocks OOD prefixes.
    id_keys = guards._validate_shard_metas(
        [{**good_meta, "keys": [["lobster_roll/cute_turn", "hard"]]}]
    )
    assert id_keys == [["lobster_roll/cute_turn", "hard"]]
    with pytest.raises(PermissionError, match="cute"):
        guards._validate_shard_metas(
            [{**good_meta, "keys": [["fraxtil_cute/song", "hard"]]}]
        )
    with pytest.raises(PermissionError, match="cute"):
        guards._validate_shard_metas([{**good_meta, "keys": [["cute\\song", "hard"]]}])
