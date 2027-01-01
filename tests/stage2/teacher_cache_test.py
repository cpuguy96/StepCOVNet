from __future__ import annotations

import dataclasses
import json
import pathlib
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    evaluation,
    models,
    teacher_accumulator,
)
from stepcovnet.stage2 import (
    teacher_cache as tc,
)


def _chart(song_key: str, n_steps: int) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.arange(n_steps, dtype=np.float64) * 0.5,
        beats=np.arange(n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.zeros((n_steps,), dtype=np.float32),
        delta_beat_next=np.zeros((n_steps,), dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def test_teacher_cache_helpers_and_validation(tmp_path: pathlib.Path) -> None:
    # is_low_ram_host exception fallback.
    class _BadOs:
        def sysconf(self, _name: str) -> int:
            raise OSError("no sysconf")

    assert tc.is_low_ram_host(os_mod=_BadOs()) is False

    # _validate_aligned_charts mismatch errors.
    ch = _chart("final_data/s1", 2)
    ref = [("final_data/s1", "hard", 2, np.array([1, 1], dtype=np.int64))]
    with pytest.raises(ValueError, match="loaded 0 charts"):
        tc._validate_aligned_charts(ref, [], 1)
    with pytest.raises(ValueError, match="Chart mismatch"):
        tc._validate_aligned_charts(ref, [_chart("final_data/s1", 3)], 1)

    # _trim_host_memory non-posix branch.
    with mock.patch.object(tc.os, "name", "nt"):
        tc._trim_host_memory()

    # _clear_charts_aux_cache clears closure cache object and skips unbound cells.
    class _FakeCache:
        cached_song_count = 1

        def __init__(self) -> None:
            self.cleared = False

        def clear(self) -> None:
            self.cleared = True

    fc = _FakeCache()

    # Construct closure explicitly containing fc, an int, and an unbound cell;
    # share fc across two charts to hit duplicate seen_caches guard.
    def _loader_with_fc() -> object:
        non_cache = 123
        if False:
            unbound = 1

        def _inner() -> object:
            return (fc, non_cache, unbound)  # type: ignore[name-defined]

        return _inner

    ch2_dup = _chart("final_data/s2", 2)
    ch._song_audio_loader = _loader_with_fc()  # type: ignore[method-assign]
    ch2_dup._song_audio_loader = _loader_with_fc()  # type: ignore[method-assign]
    tc._clear_charts_aux_cache([ch, ch2_dup])
    assert fc.cleared is True

    # cache_selection_teacher_logits parameter validation errors.
    out_p = tmp_path / "out.npz"
    with pytest.raises(ValueError, match="top_k"):
        tc.cache_selection_teacher_logits(["a.pt"], out_p, top_k=0)
    with pytest.raises(ValueError, match="temperature"):
        tc.cache_selection_teacher_logits(["a.pt"], out_p, temperature=0.0)
    with pytest.raises(ValueError, match="temperature"):
        tc.cache_selection_teacher_logits(["a.pt"], out_p, temperature=float("inf"))
    with pytest.raises(ValueError, match="blend_mode"):
        tc.cache_selection_teacher_logits(["a.pt"], out_p, blend_mode="bad")
    with pytest.raises(ValueError, match="shard_output_paths length"):
        tc.cache_selection_teacher_logits(
            ["a.pt"], out_p, shard_output_paths=["s1.npz", "s2.npz"]
        )


def test_teacher_cache_multi_model_shards_low_ram_and_cuda_swap(
    tmp_path: pathlib.Path,
) -> None:
    ds_mert_a = config.SelectionDatasetConfig(
        training_index_path="final_data/idx_a.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=1,
        lazy_audio_cache_size=1,
    )
    ds_mert_b = config.SelectionDatasetConfig(
        training_index_path="final_data/idx_b.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=2,
        lazy_audio_cache_size=1,
    )
    exp_a = config.SelectionExperimentConfig(
        dataset=ds_mert_a,
        model=config.SelectionModelConfig(model_type="ddc_lstm", lstm_units=8),
        run=config.SelectionRunConfig(),
    )
    exp_b = config.SelectionExperimentConfig(
        dataset=ds_mert_b,
        model=config.SelectionModelConfig(model_type="ddc_lstm", lstm_units=8),
        run=config.SelectionRunConfig(),
    )
    ch0 = _chart("final_data/zero", 0)
    ch1 = _chart("final_data/s1", 2)
    ch2 = _chart("final_data/s2", 2)

    class _FakeDev:
        type = "cuda"

        def __str__(self) -> str:
            return "cuda:0"

    class _FakeMdl(torch.nn.Module):
        def to(self, *_a: object, **_kw: object) -> _FakeMdl:
            return self

    # 1) Conflicting duplicate chart key still errors; exact duplicate dedups
    #    before max_charts slicing; ID song title containing "cute" is allowed.
    ch1_conflict = _chart("final_data/s1", 3)
    with (
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            return_value=(_FakeMdl(), exp_a, {}),
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[ch1, ch1_conflict],
            autospec=True,
        ),
        pytest.raises(ValueError, match="conflicting chart data"),
    ):
        tc.cache_selection_teacher_logits(
            ["final_data/m1.pt"], tmp_path / "dup.npz", device="cpu"
        )

    ch_id_cute = _chart("lobster_roll/cute_turn", 2)
    ch1_dup = _chart("final_data/s1", 2)
    with (
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            return_value=(_FakeMdl(), exp_a, {}),
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[ch1, ch1_dup, ch_id_cute],
            autospec=True,
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=lambda _m, chs, *a, **kw: [
                np.zeros((c.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
                for c in chs
            ],
            autospec=True,
        ),
    ):
        rep_dedup = tc.cache_selection_teacher_logits(
            ["final_data/m1.pt"],
            tmp_path / "dedup_ok.npz",
            device="cpu",
            max_charts=2,
            use_amp=False,
        )
    assert rep_dedup["n_charts"] == 2
    assert (tmp_path / "dedup_ok.npz").is_file()

    # merge_teacher_bundles deduplicates identical charts before max_charts slicing.
    cfg_json = tmp_path / "merge_cfg.json"
    cfg_json.write_text(json.dumps(exp_a.as_dict()), encoding="utf-8")
    with mock.patch.object(
        datasets,
        "load_selection_split",
        return_value=[ch1, ch1_dup, ch_id_cute],
        autospec=True,
    ):
        rep_merge = tc.merge_teacher_bundles(
            [tmp_path / "dedup_ok.npz"],
            tmp_path / "merged_dedup.npz",
            dataset_config_path=cfg_json,
            max_charts=2,
        )
    assert rep_merge["n_charts"] == 2
    assert rep_merge["n_steps"] == 4

    with (
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            return_value=(_FakeMdl(), exp_a, {}),
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[_chart("fraxtil_cute/song", 2)],
            autospec=True,
        ),
        pytest.raises(PermissionError, match="cute"),
    ):
        tc.cache_selection_teacher_logits(
            ["final_data/m1.pt"], tmp_path / "ood.npz", device="cpu"
        )

    # 2) Two models on simulated CUDA with shard_output_paths, low_ram=True,
    #    chunk_precompute_aux=True, zero-step chart, and cache eviction across backbones.
    m1_p = tmp_path / "final_data_m1.pt"
    m2_p = tmp_path / "final_data_m2.pt"
    meta_payload = {
        "experiment": {
            "dataset": {"mert_file_suffix": ".mert.npy", "audio_radius": 1},
            "model": {"model_type": "ddc_lstm"},
        }
    }
    torch.save(meta_payload, m1_p)
    torch.save(meta_payload, m2_p)
    shard1 = tmp_path / "s1.npz"
    shard2 = tmp_path / "s2.npz"
    with (
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            side_effect=[(_FakeMdl(), exp_a, {}), (_FakeMdl(), exp_b, {})],
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            side_effect=[[ch0, ch1, ch2], [ch0, ch1, ch2]],
            autospec=True,
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=lambda _m, chs, *a, **kw: [
                np.zeros((c.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
                for c in chs
            ],
            autospec=True,
        ),
        mock.patch.object(torch.cuda, "empty_cache", autospec=True) as mock_empty,
    ):
        rep = tc.cache_selection_teacher_logits(
            [str(m1_p), str(m2_p)],
            tmp_path / "unused.npz",
            device=_FakeDev(),  # type: ignore[arg-type]
            is_low_ram_fn=lambda: True,
            shard_output_paths=[shard1, shard2],
            use_amp=False,
        )
    assert rep["n_charts"] == 2
    assert shard1.is_file() and shard2.is_file()
    mock_empty.assert_called()

    # 3) Model 1 populates last_prewarmed_radius (low_ram=False), model 2 shares
    #    cache_key with different radius + chunk_precompute_aux=True (low_ram=True)
    #    -> hits eviction.
    exp_a_big = dataclasses.replace(
        exp_a, dataset=dataclasses.replace(exp_a.dataset, lazy_audio_cache_size=10)
    )
    exp_b_same_idx = dataclasses.replace(
        exp_a,
        dataset=dataclasses.replace(
            exp_a.dataset, audio_radius=2, lazy_audio_cache_size=1
        ),
    )
    m2_r2_p = tmp_path / "final_data_m2_r2.pt"
    torch.save(
        {
            "experiment": {
                "dataset": {"mert_file_suffix": ".mert.npy", "audio_radius": 2},
                "model": {"model_type": "ddcl_convlstm"},
            }
        },
        m2_r2_p,
    )
    # Flip low_ram_flag to True when model 2 loads (after model 1 exits line 497).
    low_ram_flag = {"val": False}
    load_seq = iter([(_FakeMdl(), exp_a_big, {}), (_FakeMdl(), exp_b_same_idx, {})])

    def _load_and_flip(*_a: object, **_kw: object) -> object:
        item = next(load_seq)
        if item[1] is exp_b_same_idx:
            low_ram_flag["val"] = True
        return item

    with (
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            side_effect=_load_and_flip,
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            side_effect=[[ch1, ch2]],
            autospec=True,
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=lambda _m, chs, *a, **kw: [
                np.zeros((c.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
                for c in chs
            ],
            autospec=True,
        ),
    ):
        rep_evict = tc.cache_selection_teacher_logits(
            [str(m1_p), str(m2_r2_p)],
            tmp_path / "evict.npz",
            device="cpu",
            is_low_ram_fn=lambda: low_ram_flag["val"],
            use_amp=False,
        )
    assert rep_evict["n_charts"] == 2


def test_teacher_cache_skips_unused_accum_memmap_parity_and_cleanup(
    tmp_path: pathlib.Path,
) -> None:
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="final_data/idx_a.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=1,
        lazy_audio_cache_size=4,
    )
    exp = config.SelectionExperimentConfig(
        dataset=ds_cfg,
        model=config.SelectionModelConfig(model_type="ddc_lstm", lstm_units=8),
        run=config.SelectionRunConfig(),
    )
    ch0 = _chart("final_data/zero", 0)
    ch1 = _chart("final_data/s1", 3)
    ch2 = _chart("final_data/s2", 2)
    rng = np.random.default_rng(42)
    logits_1 = [
        np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32),
        rng.standard_normal((3, constants.N_ARROW_CLASSES)).astype(np.float32),
        rng.standard_normal((2, constants.N_ARROW_CLASSES)).astype(np.float32),
    ]
    logits_2 = [
        np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32),
        rng.standard_normal((3, constants.N_ARROW_CLASSES)).astype(np.float32),
        rng.standard_normal((2, constants.N_ARROW_CLASSES)).astype(np.float32),
    ]

    class _FakeMdl(torch.nn.Module):
        def to(self, *_a: object, **_kw: object) -> _FakeMdl:
            return self

    m1_p = tmp_path / "final_data_m1.pt"
    m2_p = tmp_path / "final_data_m2.pt"
    meta_payload = {
        "experiment": {
            "dataset": {"mert_file_suffix": ".mert.npy", "audio_radius": 1},
            "model": {"model_type": "ddc_lstm"},
        }
    }
    torch.save(meta_payload, m1_p)
    torch.save(meta_payload, m2_p)

    # 1) Non-sharded parity: in-RAM vs memmap (threshold=0) is bit-exact.
    def _run_non_sharded(
        out_p: pathlib.Path, *, low_ram: bool, blend_mode: str = "probs"
    ) -> list[pathlib.Path]:
        seen_paths: list[pathlib.Path] = []
        orig_alloc = teacher_accumulator.allocate_logits_accumulator

        def _spy_alloc(
            *args: object, **kwargs: object
        ) -> teacher_accumulator.LogitsAccumulator:
            acc = orig_alloc(*args, **kwargs)  # type: ignore[arg-type]
            if acc.temp_path is not None:
                seen_paths.append(acc.temp_path)
            return acc

        with (
            mock.patch.object(teacher_accumulator, "MEMMAP_THRESHOLD_BYTES", 0),
            mock.patch.object(
                teacher_accumulator,
                "allocate_logits_accumulator",
                side_effect=_spy_alloc,
                autospec=True,
            ),
            mock.patch.object(
                models,
                "load_selection_checkpoint",
                side_effect=[(_FakeMdl(), exp, {}), (_FakeMdl(), exp, {})],
                autospec=True,
            ),
            mock.patch.object(
                datasets,
                "load_selection_split",
                return_value=[ch0, ch1, ch2],
                autospec=True,
            ),
            mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
            mock.patch.object(
                evaluation,
                "predict_charts_logits_batched",
                side_effect=[logits_1, logits_2],
                autospec=True,
            ),
        ):
            tc.cache_selection_teacher_logits(
                [str(m1_p), str(m2_p)],
                out_p,
                blend_mode=blend_mode,
                device="cpu",
                is_low_ram_fn=lambda: low_ram,
                use_amp=False,
                top_k=32,
            )
        return seen_paths

    for mode in ("probs", "logits"):
        out_ram = tmp_path / f"ram_{mode}.npz"
        out_mm = tmp_path / f"mm_{mode}.npz"
        assert _run_non_sharded(out_ram, low_ram=False, blend_mode=mode) == []
        mm_paths = _run_non_sharded(out_mm, low_ram=True, blend_mode=mode)
        assert len(mm_paths) == 1
        assert not mm_paths[0].exists()
        with (
            np.load(out_ram, allow_pickle=False) as d_ram,
            np.load(out_mm, allow_pickle=False) as d_mm,
        ):
            assert sorted(d_ram.files) == sorted(d_mm.files)
            for name in d_ram.files:
                np.testing.assert_array_equal(d_ram[name], d_mm[name])

    # 2) Sharded path skips unused `accum` completely and frees each memmap right after write.
    shard1_mm = tmp_path / "s1_mm.npz"
    shard2_mm = tmp_path / "s2_mm.npz"
    alloc_calls: list[teacher_accumulator.LogitsAccumulator] = []
    orig_alloc = teacher_accumulator.allocate_logits_accumulator

    def _spy_alloc_shard(
        *args: object, **kwargs: object
    ) -> teacher_accumulator.LogitsAccumulator:
        acc = orig_alloc(*args, **kwargs)  # type: ignore[arg-type]
        alloc_calls.append(acc)
        return acc

    orig_pack = tc.teacher_bundle_io.pack_and_write_logits_bundle
    pack_snapshots: list[list[bool]] = []

    def _spy_pack(*args: object, **kwargs: object) -> tuple[int, dict[str, float]]:
        res = orig_pack(*args, **kwargs)
        pack_snapshots.append(
            [a.temp_path is not None and a.temp_path.exists() for a in alloc_calls]
        )
        return res

    with (
        mock.patch.object(teacher_accumulator, "MEMMAP_THRESHOLD_BYTES", 0),
        mock.patch.object(
            teacher_accumulator,
            "allocate_logits_accumulator",
            side_effect=_spy_alloc_shard,
            autospec=True,
        ),
        mock.patch.object(
            tc.teacher_bundle_io,
            "pack_and_write_logits_bundle",
            side_effect=_spy_pack,
            autospec=True,
        ),
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            side_effect=[(_FakeMdl(), exp, {}), (_FakeMdl(), exp, {})],
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[ch0, ch1, ch2],
            autospec=True,
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=[logits_1, logits_2],
            autospec=True,
        ),
    ):
        tc.cache_selection_teacher_logits(
            [str(m1_p), str(m2_p)],
            tmp_path / "unused_out.npz",
            device="cpu",
            is_low_ram_fn=lambda: True,
            shard_output_paths=[shard1_mm, shard2_mm],
            use_amp=False,
        )
    # Only 2 shard accumulators allocated (NO unused 3rd `accum`!).
    # Both share ONE subgroup pass, and shard 0 memmap is unlinked before shard 1 packs!
    assert len(alloc_calls) == 2
    assert all(
        a.temp_path is not None and not a.temp_path.exists() for a in alloc_calls
    )
    assert pack_snapshots == [[True, True], [False, True]]

    # 3) Exception during inference cleans up temp memmap files immediately.
    err_allocs: list[teacher_accumulator.LogitsAccumulator] = []

    def _spy_alloc_err(
        *args: object, **kwargs: object
    ) -> teacher_accumulator.LogitsAccumulator:
        acc = orig_alloc(*args, **kwargs)  # type: ignore[arg-type]
        err_allocs.append(acc)
        return acc

    with (
        mock.patch.object(teacher_accumulator, "MEMMAP_THRESHOLD_BYTES", 0),
        mock.patch.object(
            teacher_accumulator,
            "allocate_logits_accumulator",
            side_effect=_spy_alloc_err,
            autospec=True,
        ),
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            return_value=(_FakeMdl(), exp, {}),
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[ch0, ch1, ch2],
            autospec=True,
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=RuntimeError("inference boom"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="inference boom"),
    ):
        tc.cache_selection_teacher_logits(
            [str(m1_p)],
            tmp_path / "err_out.npz",
            device="cpu",
            is_low_ram_fn=lambda: True,
            use_amp=False,
        )
    assert len(err_allocs) == 1
    assert err_allocs[0].temp_path is not None and not err_allocs[0].temp_path.exists()


def test_teacher_cache_forwards_batch_size_to_tpu_window_batch_size(
    tmp_path: pathlib.Path,
) -> None:
    """Verify cache_selection_teacher_logits forwards batch_size to tpu_itgpt_window_batch_size."""
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
        ),
        model=config.SelectionModelConfig(model_type="k4_itgpt"),
        run=config.SelectionRunConfig(),
    )
    ckpt_p = tmp_path / "final_data_m.pt"
    torch.save(
        {
            "experiment": {
                "dataset": {
                    "mert_file_suffix": exp.dataset.mert_file_suffix,
                    "audio_radius": exp.dataset.audio_radius,
                },
                "model": {"model_type": "k4_itgpt"},
            }
        },
        ckpt_p,
    )
    ch = _chart("final_data/tpu", 3)
    seen_tpu_bs: list[int] = []

    def _capture(_m, chs, *a, **kw):
        seen_tpu_bs.append(int(kw["tpu_itgpt_window_batch_size"]))
        return [
            np.zeros((c.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
            for c in chs
        ]

    class _FakeMdl(torch.nn.Module):
        def to(self, *_a: object, **_kw: object) -> _FakeMdl:
            return self

    for req_bs, expected_bs in ((64, 64), (4, 4), (1, 1), (0, 1)):
        seen_tpu_bs.clear()
        with (
            mock.patch.object(
                models,
                "load_selection_checkpoint",
                return_value=(_FakeMdl(), exp, {}),
                autospec=True,
            ),
            mock.patch.object(
                datasets,
                "load_selection_split",
                return_value=[ch],
                autospec=True,
            ),
            mock.patch.object(
                evaluation,
                "predict_charts_logits_batched",
                side_effect=_capture,
                autospec=True,
            ),
        ):
            tc.cache_selection_teacher_logits(
                [str(ckpt_p)],
                tmp_path / f"out_{req_bs}.npz",
                device="cpu",
                batch_size=req_bs,
                is_low_ram_fn=lambda: False,
                use_amp=False,
            )
        assert seen_tpu_bs == [expected_bs]
