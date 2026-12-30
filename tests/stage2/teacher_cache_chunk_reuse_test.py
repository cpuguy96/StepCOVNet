from __future__ import annotations

import dataclasses
import os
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


def test_attack_sustain_single_pass_sharded_and_core_aux_preserved(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STEPCOVNET_AUX_CACHE_DIR", raising=False)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="final_data/idx_muq.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=5,
        lazy_audio_cache_size=1,
    )
    exp_as = config.SelectionExperimentConfig(
        dataset=ds_cfg,
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            use_mert_attack_sustain=True,
        ),
        run=config.SelectionRunConfig(),
    )
    ckpts: list[pathlib.Path] = []
    for idx in range(3):
        p = tmp_path / f"final_data_k4_{idx}.pt"
        torch.save(
            {
                "experiment": {
                    "dataset": {"mert_file_suffix": ".muq.npy", "audio_radius": 5},
                    "model": {
                        "model_type": constants.MODEL_TYPE_K4_ITGPT,
                        "use_mert_attack_sustain": True,
                    },
                }
            },
            p,
        )
        ckpts.append(p)
        assert tc.peek_checkpoint_needs_ddcl_pooled(p) is True

    class _FakeCache:
        cached_song_count = 1

        def __init__(self) -> None:
            self.clear_count = 0

        def clear(self) -> None:
            self.clear_count += 1

    class _AttrLoader:
        def __init__(self, cache: _FakeCache) -> None:
            self._song_audio_cache = cache

    class _FakeMdl(torch.nn.Module):
        def to(self, *_a: object, **_kw: object) -> _FakeMdl:
            return self

    def _make_charts() -> tuple[list[datasets.SelectionChart], _FakeCache]:
        lru = _FakeCache()
        c1 = _chart("final_data/song_a", 3)
        c2 = _chart("final_data/song_b", 2)
        for ch in (c1, c2):
            ch._song_audio_loader = _AttrLoader(lru)  # type: ignore[assignment]
            ch._motif_index_cache = (("k",), np.zeros((ch.n_steps, 1), dtype=np.int32))  # type: ignore[assignment]
            ch._mert_accent_cache = (5, np.zeros((ch.n_steps,), dtype=np.float32))
            ch._sustain_to_next_cache = (5, np.zeros((ch.n_steps,), dtype=np.float32))
            ch._local_audio_sim_cache = (5, np.zeros((ch.n_steps, 1), dtype=np.float32))
            ch._drum_local_sim_cache = np.zeros((ch.n_steps, 1), dtype=np.float32)
            ch._chroma_contour_sim_cache = np.zeros((ch.n_steps, 1), dtype=np.float32)
            ch._drum_repeat_mask_cache = np.zeros((ch.n_steps,), dtype=np.bool_)
        return [c1, c2], lru

    rng = np.random.default_rng(7)
    per_model_logits = [
        [
            rng.standard_normal((3, constants.N_ARROW_CLASSES)).astype(np.float32),
            rng.standard_normal((2, constants.N_ARROW_CLASSES)).astype(np.float32),
        ]
        for _ in range(3)
    ]

    # Low-RAM sharded run: 1 full-corpus core prewarm + 2 chunk pooled-only prewarms
    # (NOT 3 models * 2 chunks = 6!), single subgroup pass, core aux preserved, bit-exact.
    def _run_sharded(
        out_dir: pathlib.Path, *, low_ram: bool
    ) -> tuple[list[dict[str, object]], list[datasets.SelectionChart], _FakeCache]:
        out_dir.mkdir(parents=True, exist_ok=True)
        charts_run, lru_run = _make_charts()
        prewarm_log: list[dict[str, object]] = []
        chunk_model_calls = 0

        def _spy_pre(
            chs: list[datasets.SelectionChart], _ds: object, **kw: object
        ) -> None:
            prewarm_log.append(
                {
                    "len": len(chs),
                    "include_pooled": kw.get("include_ddcl_mert_pooled"),
                    "save_pooled": kw.get("save_pooled_to_disk"),
                    "num_workers": kw.get("num_workers"),
                    "env_cache": os.environ.get("STEPCOVNET_AUX_CACHE_DIR"),
                }
            )
            if kw.get("include_ddcl_mert_pooled"):
                for ch in chs:
                    ch._ddcl_mert_pooled_cache = (
                        5,
                        np.zeros((ch.n_steps, 2, 4), dtype=np.float32),
                    )
                    ch._aux_cache[(0,)] = np.zeros((ch.n_steps, 1), dtype=np.float32)
                    ch._motif_v3_cand_cache[(0,)] = (  # type: ignore[assignment]
                        np.zeros((1,), dtype=np.float32),
                        np.zeros((1,), dtype=np.int64),
                        np.zeros((1,), dtype=np.bool_),
                    )

        def _spy_pred(
            _m: object, chs: list[datasets.SelectionChart], *_a: object, **_kw: object
        ) -> list[np.ndarray]:
            nonlocal chunk_model_calls
            m_i = chunk_model_calls % 3
            chunk_idx = chunk_model_calls // 3
            chunk_model_calls += 1
            for ch in chs:
                # Core aux survives across chunks & models in same radius!
                assert ch._motif_index_cache is not None
                assert ch._mert_accent_cache is not None
                assert ch._sustain_to_next_cache is not None
                assert ch._local_audio_sim_cache is not None
                assert ch._drum_local_sim_cache is not None
                assert ch._chroma_contour_sim_cache is not None
                assert ch._drum_repeat_mask_cache is not None
                # Pooled stays warm across all 3 models inside the single chunk pass!
                assert ch._ddcl_mert_pooled_cache is not None
            return (
                [per_model_logits[m_i][chunk_idx]] if low_ram else per_model_logits[m_i]
            )

        with (
            mock.patch.object(
                models,
                "load_selection_checkpoint",
                side_effect=[(_FakeMdl(), exp_as, {}) for _ in range(3)],
                autospec=True,
            ),
            mock.patch.object(
                datasets,
                "load_selection_split",
                return_value=charts_run,
                autospec=True,
            ),
            mock.patch.object(
                datasets,
                "precompute_selection_aux",
                side_effect=_spy_pre,
                autospec=True,
            ),
            mock.patch.object(
                evaluation,
                "predict_charts_logits_batched",
                side_effect=_spy_pred,
                autospec=True,
            ),
        ):
            tc.cache_selection_teacher_logits(
                [str(p) for p in ckpts],
                out_dir / "unused.npz",
                device="cpu",
                is_low_ram_fn=lambda: low_ram,
                shard_output_paths=[out_dir / f"s{i}.npz" for i in range(3)],
                lazy_audio_cache_size=1 if low_ram else 10,
                use_amp=False,
            )
        return prewarm_log, charts_run, lru_run

    lo_dir = tmp_path / "lo"
    hi_dir = tmp_path / "hi"
    lo_log, lo_charts, lo_lru = _run_sharded(lo_dir, low_ram=True)
    hi_log, _hi_charts, _hi_lru = _run_sharded(hi_dir, low_ram=False)

    assert "STEPCOVNET_AUX_CACHE_DIR" not in os.environ
    assert lo_log == [
        {
            "len": 2,
            "include_pooled": False,
            "save_pooled": None,
            "num_workers": 0,
            "env_cache": None,
        },
        {
            "len": 1,
            "include_pooled": True,
            "save_pooled": False,
            "num_workers": 0,
            "env_cache": "0",
        },
        {
            "len": 1,
            "include_pooled": True,
            "save_pooled": False,
            "num_workers": 0,
            "env_cache": "0",
        },
    ]
    assert hi_log == [
        {
            "len": 2,
            "include_pooled": True,
            "save_pooled": None,
            "num_workers": 0,
            "env_cache": None,
        }
    ]
    # 1 clear right after upfront core-only prewarm + 2 per-chunk clears.
    assert lo_lru.clear_count >= 3
    assert all(ch._ddcl_mert_pooled_cache is None for ch in lo_charts)
    assert all(len(ch._aux_cache) == 0 for ch in lo_charts)
    assert all(len(ch._motif_v3_cand_cache) == 0 for ch in lo_charts)
    for i in range(3):
        with (
            np.load(lo_dir / f"s{i}.npz", allow_pickle=False) as d_lo,
            np.load(hi_dir / f"s{i}.npz", allow_pickle=False) as d_hi,
        ):
            assert sorted(d_lo.files) == sorted(d_hi.files)
            for name in d_lo.files:
                np.testing.assert_array_equal(d_lo[name], d_hi[name])

    # Exception during shard 0 write cleans up ALL open shard memmaps (0 leaks).
    err_allocs: list[teacher_accumulator.LogitsAccumulator] = []
    orig_alloc = teacher_accumulator.allocate_logits_accumulator

    def _spy_alloc(*a: object, **kw: object) -> teacher_accumulator.LogitsAccumulator:
        acc = orig_alloc(*a, **kw)  # type: ignore[arg-type]
        err_allocs.append(acc)
        return acc

    charts_err, _ = _make_charts()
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
            side_effect=[(_FakeMdl(), exp_as, {}) for _ in range(3)],
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts_err, autospec=True
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=lambda _m, chs, *_a, **_kw: [
                np.zeros((ch.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
                for ch in chs
            ],
            autospec=True,
        ),
        mock.patch.object(
            tc.teacher_bundle_io,
            "pack_and_write_logits_bundle",
            side_effect=RuntimeError("pack boom"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="pack boom"),
    ):
        tc.cache_selection_teacher_logits(
            [str(p) for p in ckpts],
            tmp_path / "err_unused.npz",
            device="cpu",
            is_low_ram_fn=lambda: True,
            shard_output_paths=[tmp_path / f"err_s{i}.npz" for i in range(3)],
            lazy_audio_cache_size=1,
            use_amp=False,
        )
    assert len(err_allocs) == 3
    assert all(a.temp_path is not None and not a.temp_path.exists() for a in err_allocs)


def test_same_radius_pooled_upgrade_and_loaded_attack_sustain(
    tmp_path: pathlib.Path,
) -> None:
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="final_data/idx_muq.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=5,
        lazy_audio_cache_size=1,
    )
    exp_as = config.SelectionExperimentConfig(
        dataset=ds_cfg,
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            use_mert_attack_sustain=True,
        ),
        run=config.SelectionRunConfig(),
    )
    exp_as_big = dataclasses.replace(
        exp_as, dataset=dataclasses.replace(exp_as.dataset, lazy_audio_cache_size=10)
    )
    p_r5_meta = tmp_path / "final_data_r5_meta.pt"
    p_r6_meta = tmp_path / "final_data_r6_meta.pt"
    p_no_as_meta = tmp_path / "final_data_no_as_meta.pt"
    torch.save(
        {
            "experiment": {
                "dataset": {"mert_file_suffix": ".muq.npy", "audio_radius": 5},
                "model": {
                    "model_type": constants.MODEL_TYPE_K4_ITGPT,
                    "use_mert_attack_sustain": True,
                },
            }
        },
        p_r5_meta,
    )
    torch.save(
        {
            "experiment": {
                "dataset": {"mert_file_suffix": ".muq.npy", "audio_radius": 6},
                "model": {
                    "model_type": constants.MODEL_TYPE_K4_ITGPT,
                    "use_mert_attack_sustain": True,
                },
            }
        },
        p_r6_meta,
    )
    torch.save(
        {
            "experiment": {
                "dataset": {"mert_file_suffix": ".muq.npy", "audio_radius": 5},
                "model": {
                    "model_type": constants.MODEL_TYPE_K4_ITGPT,
                    "use_mert_attack_sustain": False,
                },
            }
        },
        p_no_as_meta,
    )

    class _FakeMdl(torch.nn.Module):
        def to(self, *_a: object, **_kw: object) -> _FakeMdl:
            return self

    charts_up = [_chart("final_data/song_a", 3), _chart("final_data/song_b", 2)]
    for ch in charts_up:
        ch._motif_index_cache = (("k",), np.zeros((ch.n_steps, 1), dtype=np.int32))  # type: ignore[assignment]
    up_calls: list[tuple[int, object]] = []
    low_flag = {"val": True}
    seq_up = iter([(_FakeMdl(), exp_as, {}), (_FakeMdl(), exp_as_big, {})])

    def _load_up(*_a: object, **_kw: object) -> object:
        item = next(seq_up)
        if item[1] is exp_as_big:
            low_flag["val"] = False
        return item

    with (
        mock.patch.object(
            models, "load_selection_checkpoint", side_effect=_load_up, autospec=True
        ),
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts_up, autospec=True
        ),
        mock.patch.object(
            datasets,
            "precompute_selection_aux",
            side_effect=lambda chs, _ds, **kw: up_calls.append(
                (len(chs), kw.get("include_ddcl_mert_pooled"))
            ),
            autospec=True,
        ),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=lambda _m, chs, *_a, **_kw: [
                np.zeros((c.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
                for c in chs
            ],
            autospec=True,
        ),
    ):
        tc.cache_selection_teacher_logits(
            [str(p_r5_meta), str(p_r6_meta)],
            tmp_path / "upgrade.npz",
            device="cpu",
            is_low_ram_fn=lambda: low_flag["val"],
            use_amp=False,
        )
    # Group 0 (chunked): core-only (2, False) + 2 chunks (1, True).
    # Group 1 (same cache_key & resolved r=5, low_ram=False): upgrades to pooled (2, True)
    # without wiping core aux.
    assert up_calls == [(2, False), (1, True), (1, True), (2, True)]
    assert all(ch._motif_index_cache is not None for ch in charts_up)

    # Peek meta says use_mert_attack_sustain=False, loaded exp says True -> still pools!
    no_peek_calls: list[object] = []
    with (
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            return_value=(_FakeMdl(), exp_as_big, {}),
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[
                _chart("final_data/song_a", 3),
                _chart("final_data/song_b", 2),
            ],
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "precompute_selection_aux",
            side_effect=lambda _chs, _ds, **kw: no_peek_calls.append(
                kw.get("include_ddcl_mert_pooled")
            ),
            autospec=True,
        ),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=lambda _m, chs, *_a, **_kw: [
                np.zeros((c.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
                for c in chs
            ],
            autospec=True,
        ),
    ):
        tc.cache_selection_teacher_logits(
            [str(p_no_as_meta)],
            tmp_path / "loaded_as.npz",
            device="cpu",
            is_low_ram_fn=lambda: False,
            use_amp=False,
        )
    assert no_peek_calls == [True]


def test_pooled_to_chunked_transition_and_unmocked_integration(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import shutil
    import types

    from stepcovnet.ssl import cache as ssl_cache
    from stepcovnet.stage2.datasets import aux_disk_cache
    from stepcovnet.stage2.datasets import loader as ds_loader

    # 1) warm_pooled_upfront -> chunk_precompute_aux transition clears pooled+audio
    #    without wiping core aux, and shard_waves splits into waves on tight /tmp.
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="final_data/idx_muq.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=5,
        lazy_audio_cache_size=1,
    )
    exp_as = config.SelectionExperimentConfig(
        dataset=ds_cfg,
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            use_mert_attack_sustain=True,
        ),
        run=config.SelectionRunConfig(),
    )
    exp_as_big = dataclasses.replace(
        exp_as, dataset=dataclasses.replace(exp_as.dataset, lazy_audio_cache_size=10)
    )
    p_r5 = tmp_path / "final_data_tr_r5.pt"
    p_r6 = tmp_path / "final_data_tr_r6.pt"
    for p, rad in ((p_r5, 5), (p_r6, 6)):
        torch.save(
            {
                "experiment": {
                    "dataset": {"mert_file_suffix": ".muq.npy", "audio_radius": rad},
                    "model": {
                        "model_type": constants.MODEL_TYPE_K4_ITGPT,
                        "use_mert_attack_sustain": True,
                    },
                }
            },
            p,
        )

    class _FakeMdl(torch.nn.Module):
        def to(self, *_a: object, **_kw: object) -> _FakeMdl:
            return self

    charts_tr = [_chart("final_data/song_a", 3), _chart("final_data/song_b", 2)]
    for ch in charts_tr:
        ch._motif_index_cache = (("k",), np.zeros((ch.n_steps, 1), dtype=np.int32))  # type: ignore[assignment]
        ch._ddcl_mert_pooled_cache = (
            5,
            np.zeros((ch.n_steps, 2, 4), dtype=np.float32),
        )
    low_flag = {"val": False}
    seq_tr = iter([(_FakeMdl(), exp_as_big, {}), (_FakeMdl(), exp_as, {})])

    def _load_tr(*_a: object, **_kw: object) -> object:
        item = next(seq_tr)
        if item[1] is exp_as:
            low_flag["val"] = True
        return item

    mid_pooled_cleared: list[bool] = []
    mid_core_kept: list[bool] = []

    def _spy_pred_tr(
        _m: object, chs: list[datasets.SelectionChart], *_a: object, **_kw: object
    ) -> list[np.ndarray]:
        if low_flag["val"]:
            mid_pooled_cleared.extend(ch._ddcl_mert_pooled_cache is None for ch in chs)
            mid_core_kept.extend(ch._motif_index_cache is not None for ch in chs)
        return [
            np.zeros((c.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
            for c in chs
        ]

    with (
        mock.patch.object(
            models, "load_selection_checkpoint", side_effect=_load_tr, autospec=True
        ),
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts_tr, autospec=True
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=_spy_pred_tr,
            autospec=True,
        ),
    ):
        tc.cache_selection_teacher_logits(
            [str(p_r5), str(p_r6)],
            tmp_path / "tr_out.npz",
            device="cpu",
            is_low_ram_fn=lambda: low_flag["val"],
            use_amp=False,
        )
    # During chunked subgroup: pooled was cleared on transition while core aux survived.
    assert mid_pooled_cleared == [True, True]
    assert mid_core_kept == [True, True]
    # On exit under low_ram=True, full aux cache is released cleanly.
    assert all(ch._ddcl_mert_pooled_cache is None for ch in charts_tr)
    assert all(ch._motif_index_cache is None for ch in charts_tr)

    # Wave split on tight temp disk: 3 shards with free bytes fitting 2 -> waves [2, 1].
    p_r5_b = tmp_path / "final_data_tr_r5_b.pt"
    p_r5_c = tmp_path / "final_data_tr_r5_c.pt"
    for p in (p_r5_b, p_r5_c):
        p.write_bytes(p_r5.read_bytes())
    wave_sizes: list[int] = []
    wave_allocs: list[teacher_accumulator.LogitsAccumulator] = []
    orig_split = teacher_accumulator.split_shard_waves
    orig_alloc = teacher_accumulator.allocate_logits_accumulator

    def _spy_split(
        items: object, step_counts: object, **kw: object
    ) -> list[list[object]]:
        waves = orig_split(items, step_counts, **kw)  # type: ignore[arg-type]
        wave_sizes.extend(len(w) for w in waves)
        return waves

    def _spy_wave_alloc(
        *a: object, **kw: object
    ) -> teacher_accumulator.LogitsAccumulator:
        acc = orig_alloc(*a, **kw)  # type: ignore[arg-type]
        assert acc.is_memmap is True
        wave_allocs.append(acc)
        return acc

    shard_bytes = 5 * constants.N_ARROW_CLASSES * 4
    with (
        mock.patch.object(
            shutil,
            "disk_usage",
            return_value=types.SimpleNamespace(
                total=shard_bytes * 10, used=0, free=shard_bytes * 4 + 1
            ),
            autospec=True,
        ),
        mock.patch.object(
            teacher_accumulator,
            "split_shard_waves",
            side_effect=_spy_split,
            autospec=True,
        ),
        mock.patch.object(
            teacher_accumulator,
            "allocate_logits_accumulator",
            side_effect=_spy_wave_alloc,
            autospec=True,
        ),
        mock.patch.object(
            models,
            "load_selection_checkpoint",
            side_effect=[(_FakeMdl(), exp_as, {}) for _ in range(3)],
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[
                _chart("final_data/song_a", 3),
                _chart("final_data/song_b", 2),
            ],
            autospec=True,
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            evaluation,
            "predict_charts_logits_batched",
            side_effect=lambda _m, chs, *_a, **_kw: [
                np.zeros((c.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
                for c in chs
            ],
            autospec=True,
        ),
    ):
        tc.cache_selection_teacher_logits(
            [str(p_r5), str(p_r5_b), str(p_r5_c)],
            tmp_path / "wave_unused.npz",
            device="cpu",
            is_low_ram_fn=lambda: True,
            shard_output_paths=[tmp_path / f"w{i}.npz" for i in range(3)],
            use_amp=False,
        )
    out_wave = capsys.readouterr().out
    assert wave_sizes == [2, 1]
    assert len(wave_allocs) == 3
    assert all(a.is_memmap is True for a in wave_allocs)
    assert "wave 1/2" in out_wave and "wave 2/2" in out_wave
    assert all((tmp_path / f"w{i}.npz").is_file() for i in range(3))

    # 2) Unmocked integration: real disable_aux_disk_cache + resolve_cache_dir,
    #    real BoundedArrayLruCache + _make_song_audio_loader, and real
    #    precompute_selection_aux -> _clear_charts_pooled_and_audio_cache -> build_aux_features.
    cache_dir = tmp_path / "aux_cache"
    monkeypatch.setenv("STEPCOVNET_AUX_CACHE_DIR", str(cache_dir))
    assert aux_disk_cache.resolve_cache_dir() == cache_dir
    with teacher_accumulator.disable_aux_disk_cache():
        assert aux_disk_cache.resolve_cache_dir() is None
        with teacher_accumulator.disable_aux_disk_cache():
            assert aux_disk_cache.resolve_cache_dir() is None
    assert aux_disk_cache.resolve_cache_dir() == cache_dir

    song_cache = ssl_cache.BoundedArrayLruCache(max_songs=2)
    song_dir = tmp_path / "songs"
    song_dir.mkdir()
    audio_p = song_dir / "s1.ogg"
    audio_p.write_bytes(b"")
    mert_p = song_dir / "s1.mert.npy"
    np.save(mert_p, np.linspace(-1.0, 1.0, 40 * 8, dtype=np.float32).reshape(40, 8))
    ds_real = config.SelectionDatasetConfig(
        training_index_path="final_data/idx_real.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".mert.npy",
        audio_radius=2,
        lazy_audio_cache_size=2,
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_motif_input=True,
    )
    ch_real = _chart("final_data/s1", 4)
    ch_real.audio_path = str(audio_p)
    ch_real._song_audio_loader = ds_loader._make_song_audio_loader(
        audio_p, "final_data/s1", ds_real, tmp_path, song_cache
    )
    with teacher_accumulator.disable_aux_disk_cache():
        datasets.precompute_selection_aux(
            [ch_real],
            ds_real,
            max_aux_cache_bytes=0,
            include_ddcl_mert_pooled=True,
            save_pooled_to_disk=False,
            num_workers=1,
        )
    assert ch_real._ddcl_mert_pooled_cache is not None
    assert ch_real._mert_accent_cache is not None
    assert ch_real._sustain_to_next_cache is not None
    assert ch_real._motif_index_cache is not None
    ref_aux = datasets.build_aux_features(ch_real, ds_real)
    _ = ch_real.load_song_audio()
    assert song_cache.cached_song_count == 1

    tc._clear_charts_pooled_and_audio_cache([ch_real])
    assert ch_real._ddcl_mert_pooled_cache is None
    assert song_cache.cached_song_count == 0
    assert ch_real._mert_accent_cache is not None
    assert ch_real._sustain_to_next_cache is not None
    assert ch_real._motif_index_cache is not None
    after_aux = datasets.build_aux_features(ch_real, ds_real)
    np.testing.assert_array_equal(after_aux, ref_aux)
