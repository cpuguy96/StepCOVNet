from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import pytest

from stepcovnet.stage2 import config, constants, datasets
from stepcovnet.stage2 import teacher_bundle_io as tbio


def _write_npz_shard(
    path: pathlib.Path,
    probs: np.ndarray,
    *,
    keys: list[list[str]] | None = None,
    top_k: int = constants.N_ARROW_CLASSES,
    source_manifests: list[str] | None = None,
) -> None:
    meta = {
        "format": "stepcovnet_teacher_kd_v1",
        "top_k": top_k,
        "n_classes": constants.N_ARROW_CLASSES,
        "temperature": 1.0,
        "k4_tta": False,
        "blend_mode": "probs",
        "source_manifests": source_manifests or [],
        "keys": keys if keys is not None else [["final_data/s", "hard"]],
    }
    np.savez(
        path,
        __meta__=np.array(json.dumps(meta)),
        prob_0=probs.astype(np.float16),
    )


def test_teacher_bundle_io_write_merge_and_helpers(tmp_path: pathlib.Path) -> None:
    probs = np.full((2, constants.N_ARROW_CLASSES), 1.0 / 256.0, dtype=np.float32)
    idx_k, prob_k = tbio.pack_chart_distribution(probs, top_k=4)
    assert idx_k is not None and idx_k.shape == (2, 4)

    # .pt write with top_k < 256 (idx_k is not None).
    pt_path = tmp_path / "b.pt"
    tbio.write_teacher_bundle(
        pt_path,
        [("final_data/s", "hard", idx_k, prob_k)],
        top_k=4,
        temperature=1.0,
        k4_tta=False,
        blend_mode="probs",
    )
    assert pt_path.is_file()

    # merge_teacher_bundles validation errors.
    with pytest.raises(ValueError, match="at least one"):
        tbio.merge_teacher_bundles([], tmp_path / "out.npz")
    with pytest.raises(ValueError, match="top_k"):
        tbio.merge_teacher_bundles([pt_path], tmp_path / "out.npz", top_k=0)
    with pytest.raises(ValueError, match="temperature"):
        tbio.merge_teacher_bundles([pt_path], tmp_path / "out.npz", temperature=0.0)

    s1 = tmp_path / "s1.npz"
    s2 = tmp_path / "s2.npz"
    _write_npz_shard(s1, probs, source_manifests=["final_data/a"])
    _write_npz_shard(
        s2,
        np.full((3, constants.N_ARROW_CLASSES), 1.0 / 256.0, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        tbio.merge_teacher_bundles([s1, s2], tmp_path / "bad_shape.npz")

    # Non-matching shard_summaries length raises ValueError without clobbering output.
    _write_npz_shard(s2, probs)
    keep_out = tmp_path / "keep_out.npz"
    keep_out.write_bytes(b"existing")
    with pytest.raises(ValueError, match="shard_summaries length"):
        tbio.merge_teacher_bundles(
            [s1, s2], keep_out, shard_summaries=[tmp_path / "only.json"]
        )
    assert keep_out.read_bytes() == b"existing"
    with pytest.raises(ValueError, match="temperature"):
        tbio.merge_teacher_bundles([s1], tmp_path / "nan.npz", temperature=float("nan"))

    # Merge with dataset_config_path, max_charts, non-1.0 temperature, and zero-step chart.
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
    ch_zero = datasets.SelectionChart(
        song_key="final_data/zero",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=1.0,
        times_sec=np.zeros((0,), dtype=np.float64),
        beats=np.zeros((0,), dtype=np.float64),
        arrow_codes=np.zeros((0,), dtype=np.int64),
        delta_beat_prev=np.zeros((0,), dtype=np.float32),
        delta_beat_next=np.zeros((0,), dtype=np.float32),
        beat_phase=np.zeros((0,), dtype=np.float32),
        hold_states=np.zeros((0, 4), dtype=np.float32),
        audio_path="",
    )
    ch_ok = datasets.SelectionChart(
        song_key="final_data/s",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=1.0,
        times_sec=np.array([0.0, 0.5], dtype=np.float64),
        beats=np.array([0.0, 1.0], dtype=np.float64),
        arrow_codes=np.array([1, 4], dtype=np.int64),
        delta_beat_prev=np.array([0.0, 1.0], dtype=np.float32),
        delta_beat_next=np.array([1.0, 0.0], dtype=np.float32),
        beat_phase=np.zeros((2,), dtype=np.float32),
        hold_states=np.zeros((2, 4), dtype=np.float32),
        audio_path="",
    )
    with (
        mock.patch.object(
            config.SelectionExperimentConfig,
            "from_json",
            return_value=exp_dummy,
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[ch_zero, ch_ok],
            autospec=True,
        ),
    ):
        rep = tbio.merge_teacher_bundles(
            [s1],
            tmp_path / "merged.npz",
            dataset_config_path=ds_cfg_p,
            max_charts=2,
            temperature=2.0,
        )
        rep_all = tbio.merge_teacher_bundles(
            [s1],
            tmp_path / "merged_all.npz",
            dataset_config_path=ds_cfg_p,
            max_charts=None,
            temperature=1.0,
        )
        assert rep_all["n_charts"] == 1
    assert rep["n_charts"] == 1
    assert (
        str(ds_cfg_p)
        in json.loads(str(np.load(tmp_path / "merged.npz")["__meta__"].item()))[
            "source_manifests"
        ]
    )

    # Peek helpers return unknown tuples on missing/corrupt metadata.
    bad_pt = tmp_path / "bad.pt"
    bad_pt.write_bytes(b"not a zip")
    assert tbio._peek_checkpoint_meta(bad_pt) == ("", -1, "")
    import torch

    bad_ds_pt = tmp_path / "bad_ds.pt"
    torch.save({"experiment": {"dataset": "bad"}}, bad_ds_pt)
    assert tbio._peek_checkpoint_meta(bad_ds_pt) == ("", -1, "")
    assert tbio.peek_checkpoint_aux_sig(bad_ds_pt) == ("", "", -1, "", "", -1)
    assert tbio.peek_checkpoint_needs_ddcl_pooled(bad_pt) is True
    bad_model_pt = tmp_path / "bad_model.pt"
    torch.save({"experiment": {"model": "bad"}}, bad_model_pt)
    assert tbio.peek_checkpoint_needs_ddcl_pooled(bad_model_pt) is True
    for name, model_d, expected in (
        ("empty_mtype.pt", {"model_type": ""}, True),
        (
            "none_mtype.pt",
            {"model_type": None, "use_mert_attack_sustain": False},
            True,
        ),
        ("ddcl.pt", {"model_type": "ddcl_convlstm"}, True),
        (
            "itgpt_as.pt",
            {"model_type": "k4_itgpt", "use_mert_attack_sustain": True},
            True,
        ),
        (
            "itgpt_no_as.pt",
            {"model_type": "k4_itgpt", "use_mert_attack_sustain": False},
            False,
        ),
    ):
        ckpt_p = tmp_path / name
        torch.save({"experiment": {"model": model_d}}, ckpt_p)
        assert tbio.peek_checkpoint_needs_ddcl_pooled(ckpt_p) is expected

    # _partition_charts_by_song_budget empty, budget<=0, and multi-chunk.
    assert tbio._partition_charts_by_song_budget([], 2) == []
    assert len(tbio._partition_charts_by_song_budget([ch_ok], 0)) == 1
    ch_b = datasets.SelectionChart(
        song_key="final_data/b",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=1.0,
        times_sec=np.array([0.0], dtype=np.float64),
        beats=np.array([0.0], dtype=np.float64),
        arrow_codes=np.array([1], dtype=np.int64),
        delta_beat_prev=np.array([0.0], dtype=np.float32),
        delta_beat_next=np.array([0.0], dtype=np.float32),
        beat_phase=np.zeros((1,), dtype=np.float32),
        hold_states=np.zeros((1, 4), dtype=np.float32),
        audio_path="",
    )
    chunks = tbio._partition_charts_by_song_budget([ch_ok, ch_b], 1)
    assert len(chunks) == 2

    # collect_ds_source_manifests skips empty data_root/training_index_path/extra_sources.
    import types

    ds_cfg = types.SimpleNamespace(
        training_index_path="",
        data_root="",
        extra_sources=((), ("x", "y")),
        include_bundles=("b",),
    )
    manifests = tbio.collect_ds_source_manifests(ds_cfg)  # type: ignore[arg-type]
    assert "x" in manifests and "y" in manifests and "b" in manifests

    # pack_and_write_logits_bundle skips zero-step charts.
    n_written, _totals = tbio.pack_and_write_logits_bundle(
        tmp_path / "pw.npz",
        [("final_data/z", "hard", 0, np.zeros((0,), dtype=np.int64))],
        [np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)],
        blend_mode="probs",
        top_k=4,
        temperature=1.0,
        k4_tta=False,
    )
    assert n_written == 0

    # .pt merge and .pt pack_and_write_logits_bundle keep non-streaming path working.
    merged_pt = tmp_path / "merged.pt"
    rep_pt = tbio.merge_teacher_bundles([s1, s2], merged_pt, top_k=4)
    assert merged_pt.is_file() and rep_pt["n_charts"] == 1
    packed_pt = tmp_path / "packed.pt"
    n_pt, _ = tbio.pack_and_write_logits_bundle(
        packed_pt,
        [("final_data/s", "hard", 2, np.array([1, 4], dtype=np.int64))],
        [probs],
        blend_mode="probs",
        top_k=4,
        temperature=1.0,
        k4_tta=False,
    )
    assert packed_pt.is_file() and n_pt == 1

    # .npz merge streams without calling write_teacher_bundle and cleans up on error.
    stream_out = tmp_path / "stream_merged.npz"
    with mock.patch.object(
        tbio,
        "write_teacher_bundle",
        side_effect=AssertionError("must stream .npz without write_teacher_bundle"),
        autospec=True,
    ):
        rep_stream = tbio.merge_teacher_bundles([s1, s2], stream_out, top_k=4)
    assert stream_out.is_file() and rep_stream["n_charts"] == 1
    with np.load(stream_out, allow_pickle=False) as d_stream:
        assert "prob_0" in d_stream and "idx_0" in d_stream
    bundle_stream = datasets.load_teacher_kd_bundle(stream_out)
    assert ("final_data/s", "hard") in bundle_stream.charts
    _write_npz_shard(
        s2,
        np.full((3, constants.N_ARROW_CLASSES), 1.0 / 256.0, dtype=np.float32),
    )
    fail_stream = tmp_path / "fail_stream.npz"
    with pytest.raises(ValueError, match="shape mismatch"):
        tbio.merge_teacher_bundles([s1, s2], fail_stream, top_k=4)
    assert not fail_stream.exists()
    assert list(tmp_path.glob("*.tmp.npz")) == []
