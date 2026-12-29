from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import pathlib
import shutil
import time
import types
import typing
import warnings
from unittest import mock

import numpy as np

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_features,
    aux_shard_reuse,
)
from stepcovnet.stage2.datasets import chart as chart_mod

_GIB = 1024 * 1024 * 1024


def _write_song_assets(
    root: pathlib.Path,
    bundle: str,
    song_id: str,
    *,
    mert_arr: np.ndarray,
    suffix: str = ".muq.npy",
    stems_arr: np.ndarray | None = None,
    chroma_arr: np.ndarray | None = None,
) -> pathlib.Path:
    song_dir = root / bundle / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    audio_path = song_dir / f"{song_id}.ogg"
    audio_path.write_bytes(b"fake-audio-bytes")
    np.save(song_dir / f"{song_id}{suffix}", mert_arr)
    if stems_arr is not None:
        np.save(song_dir / f"{song_id}.stems48_44k.npy", stems_arr)
    if chroma_arr is not None:
        np.save(song_dir / f"{song_id}.chroma.npy", chroma_arr)
    return audio_path


def _make_chart(
    song_key: str,
    difficulty: str,
    audio_path: pathlib.Path,
    n_steps: int,
    *,
    bpm: float = 140.0,
    seed: int = 0,
    time_lo: float = 0.2,
    time_hi: float = 1.6,
    mert_arr: np.ndarray | None = None,
    mert_suffix: str = ".muq.npy",
    load_counter: dict[str, int] | None = None,
) -> chart_mod.SelectionChart:
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(time_lo, time_hi, size=n_steps)).astype(np.float64)
    beats = times * (bpm / 60.0)
    dprev = np.zeros((n_steps,), dtype=np.float32)
    dnext = np.zeros((n_steps,), dtype=np.float32)
    if n_steps > 1:
        diffs = np.clip(np.diff(beats), 0.0, constants.MAX_DELTA_BEATS).astype(
            np.float32
        )
        dprev[1:] = diffs
        dnext[:-1] = diffs
    beat_phase = np.mod(beats, 1.0).astype(np.float32)
    ch = chart_mod.SelectionChart(
        song_key=song_key,
        difficulty=difficulty,
        meter=8,
        bpm=bpm,
        density=float(n_steps) / max(1.0, float(beats[-1] - beats[0]))
        if n_steps > 1
        else 1.0,
        times_sec=times,
        beats=beats,
        arrow_codes=(np.arange(n_steps, dtype=np.int64) % 4) + 1,
        delta_beat_prev=dprev,
        delta_beat_next=dnext,
        beat_phase=beat_phase,
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path=str(audio_path),
    )

    def _loader() -> np.ndarray:
        if load_counter is not None:
            load_counter[song_key] = load_counter.get(song_key, 0) + 1
        if mert_arr is not None:
            return mert_arr
        npy_p = audio_path.with_name(f"{audio_path.stem}{mert_suffix}")
        return np.load(npy_p)

    ch._song_audio_loader = _loader
    return ch


def _base_cfg(
    root: pathlib.Path,
    *,
    radius: int = 2,
    suffix: str = ".muq.npy",
    use_local_sim: bool = True,
    use_drum_sim: bool = True,
    use_chroma_sim: bool = False,
    use_motif: bool = True,
    motif_top_k: int = 4,
    motif_min_sim: float = 0.5,
) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=suffix,
        audio_radius=radius,
        audio_cache_dtype="float16",
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_local_audio_sim_input=use_local_sim,
        use_drum_local_sim_input=use_drum_sim,
        use_chroma_contour_sim_input=use_chroma_sim,
        use_motif_input=use_motif,
        motif_version=3,
        motif_top_k=motif_top_k,
        motif_min_sim=motif_min_sim,
        mirror_augment=False,
        lazy_audio_cache_size=192,
    )


def _assert_charts_equal(
    got: list[chart_mod.SelectionChart],
    ref: list[chart_mod.SelectionChart],
    ds_cfg: config.SelectionDatasetConfig,
) -> None:
    assert len(got) == len(ref)
    for g, r in zip(got, ref, strict=True):
        if ds_cfg.use_mert_accent_input:
            assert g._mert_accent_cache is not None and r._mert_accent_cache is not None
            np.testing.assert_array_equal(
                g._mert_accent_cache[1], r._mert_accent_cache[1]
            )
        if ds_cfg.use_sustain_to_next_input:
            assert (
                g._sustain_to_next_cache is not None
                and r._sustain_to_next_cache is not None
            )
            np.testing.assert_array_equal(
                g._sustain_to_next_cache[1], r._sustain_to_next_cache[1]
            )
        if ds_cfg.use_local_audio_sim_input:
            assert (
                g._local_audio_sim_cache is not None
                and r._local_audio_sim_cache is not None
            )
            np.testing.assert_allclose(
                g._local_audio_sim_cache[1], r._local_audio_sim_cache[1], atol=1e-3
            )
        if ds_cfg.use_drum_local_sim_input:
            assert (
                g._drum_local_sim_cache is not None
                and r._drum_local_sim_cache is not None
            )
            np.testing.assert_array_equal(
                g._drum_local_sim_cache, r._drum_local_sim_cache
            )
        if ds_cfg.use_chroma_contour_sim_input:
            assert (
                g._chroma_contour_sim_cache is not None
                and r._chroma_contour_sim_cache is not None
            )
            np.testing.assert_array_equal(
                g._chroma_contour_sim_cache, r._chroma_contour_sim_cache
            )
        if ds_cfg.use_motif_input:
            assert g._motif_index_cache is not None and r._motif_index_cache is not None
            gm, rm = g._motif_index_cache[1], r._motif_index_cache[1]
            np.testing.assert_array_equal(gm.match_idx, rm.match_idx)
            np.testing.assert_array_equal(gm.match_sim, rm.match_sim)
            np.testing.assert_array_equal(gm.match_beat_lag, rm.match_beat_lag)
            if rm.cand_idx is not None:
                assert gm.cand_idx is not None
                np.testing.assert_array_equal(gm.cand_idx, rm.cand_idx)
                assert gm.cand_sim is not None and rm.cand_sim is not None
                np.testing.assert_array_equal(gm.cand_sim, rm.cand_sim)
                assert gm.cand_beat_lag is not None and rm.cand_beat_lag is not None
                np.testing.assert_array_equal(gm.cand_beat_lag, rm.cand_beat_lag)
        assert (
            g._ddcl_mert_pooled_cache is not None
            and r._ddcl_mert_pooled_cache is not None
        )
        np.testing.assert_array_equal(
            g._ddcl_mert_pooled_cache[1], r._ddcl_mert_pooled_cache[1]
        )


def _write_legacy_core_npz(
    core_path: pathlib.Path,
    cache_key: str,
    charts: list[chart_mod.SelectionChart],
    ds_cfg: config.SelectionDatasetConfig,
    *,
    motif_k: int,
) -> None:
    counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
    arrays: dict[str, np.ndarray] = {
        "cache_key": np.asarray(cache_key),
        "radius": np.asarray(int(ds_cfg.audio_radius), dtype=np.int64),
        "step_counts": counts,
    }
    if ds_cfg.use_mert_accent_input:
        arrays["mert_accent"] = np.concatenate(
            [
                c._mert_accent_cache[1]
                for c in charts
                if c._mert_accent_cache is not None
            ],
            axis=0,
        )
    if ds_cfg.use_sustain_to_next_input:
        arrays["sustain_to_next"] = np.concatenate(
            [
                c._sustain_to_next_cache[1]
                for c in charts
                if c._sustain_to_next_cache is not None
            ],
            axis=0,
        )
    if ds_cfg.use_local_audio_sim_input:
        arrays["local_audio_sim"] = np.concatenate(
            [
                c._local_audio_sim_cache[1]
                for c in charts
                if c._local_audio_sim_cache is not None
            ],
            axis=0,
        )
    if ds_cfg.use_drum_local_sim_input:
        arrays["drum_local_sim"] = np.concatenate(
            [
                c._drum_local_sim_cache
                for c in charts
                if c._drum_local_sim_cache is not None
            ],
            axis=0,
        )
    if ds_cfg.use_chroma_contour_sim_input:
        arrays["chroma_contour_sim"] = np.concatenate(
            [
                c._chroma_contour_sim_cache
                for c in charts
                if c._chroma_contour_sim_cache is not None
            ],
            axis=0,
        )
    if ds_cfg.use_motif_input:
        ms = [
            c._motif_index_cache[1] for c in charts if c._motif_index_cache is not None
        ]
        if motif_k > 1:
            arrays["motif_cand_idx"] = np.concatenate(
                [m.cand_idx for m in ms if m.cand_idx is not None], axis=0
            )
            arrays["motif_cand_sim"] = np.concatenate(
                [m.cand_sim for m in ms if m.cand_sim is not None], axis=0
            )
            arrays["motif_cand_beat_lag"] = np.concatenate(
                [m.cand_beat_lag for m in ms if m.cand_beat_lag is not None], axis=0
            )
        else:
            arrays["motif_match_idx"] = np.concatenate(
                [m.match_idx for m in ms], axis=0
            )
            arrays["motif_match_sim"] = np.concatenate(
                [m.match_sim for m in ms], axis=0
            )
            arrays["motif_match_beat_lag"] = np.concatenate(
                [m.match_beat_lag for m in ms], axis=0
            )
    typing.cast(typing.Any, np.savez)(core_path, **arrays)


def test_resolve_aux_num_workers_caps_auto_and_honors_overrides(
    tmp_path: pathlib.Path,
) -> None:
    ds_cfg = _base_cfg(tmp_path)
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop(aux_features.AUX_NUM_WORKERS_ENV_VAR, None)
        with mock.patch.object(
            aux_features.os, "cpu_count", return_value=24, autospec=True
        ):
            assert aux_features._resolve_aux_num_workers(0, ds_cfg, 100) == 4
            assert aux_features._resolve_aux_num_workers(0, ds_cfg, 2) == 2
            assert aux_features._resolve_aux_num_workers(6, ds_cfg, 100) == 6
            assert aux_features._resolve_aux_num_workers(6, ds_cfg, 3) == 3
    with mock.patch.dict(os.environ, {aux_features.AUX_NUM_WORKERS_ENV_VAR: "7"}):
        assert aux_features._resolve_aux_num_workers(0, ds_cfg, 100) == 7
    with (
        mock.patch.dict(os.environ, {aux_features.AUX_NUM_WORKERS_ENV_VAR: "bad"}),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        assert aux_features._resolve_aux_num_workers(0, ds_cfg, 100) == 4
        assert any("STEPCOVNET_AUX_NUM_WORKERS" in str(w.message) for w in caught)
    with (
        mock.patch.dict(os.environ, {aux_features.AUX_NUM_WORKERS_ENV_VAR: "0"}),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        assert aux_features._resolve_aux_num_workers(0, ds_cfg, 100) == 4
        assert len(caught) == 1


def test_indexed_cross_machine_shard_merge_and_streaming(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(7)
    local_root_a = tmp_path / "local_a"
    local_root_b = tmp_path / "local_b"
    colab_root_a = tmp_path / "colab_a"
    colab_root_b = tmp_path / "colab_b"
    cache_a = tmp_path / "cache_a"
    cache_b = tmp_path / "cache_b"
    cache_merged = tmp_path / "cache_merged"
    cache_ref = tmp_path / "cache_ref"
    for d in (cache_a, cache_b, cache_merged, cache_ref):
        d.mkdir()

    mert_a = rng.standard_normal((220, 16)).astype(np.float16)
    mert_b = rng.standard_normal((240, 16)).astype(np.float16)
    stems_a = np.abs(rng.standard_normal((12, 48, 36))).astype(np.float32) + 0.1
    stems_b = np.abs(rng.standard_normal((12, 48, 36))).astype(np.float32) + 0.1
    chroma_a = rng.uniform(0.0, 1.0, (12, 240)).astype(np.float32)
    chroma_b = rng.uniform(0.0, 1.0, (12, 260)).astype(np.float32)

    pa_local = _write_song_assets(
        local_root_a,
        "pack_a",
        "s1",
        mert_arr=mert_a,
        stems_arr=stems_a,
        chroma_arr=chroma_a,
    )
    pb_local = _write_song_assets(
        local_root_b,
        "pack_b",
        "s2",
        mert_arr=mert_b,
        stems_arr=stems_b,
        chroma_arr=chroma_b,
    )
    pa_colab = _write_song_assets(
        colab_root_a,
        "pack_a",
        "s1",
        mert_arr=mert_a,
        stems_arr=stems_a,
        chroma_arr=chroma_a,
    )
    pb_colab = _write_song_assets(
        colab_root_b,
        "pack_b",
        "s2",
        mert_arr=mert_b,
        stems_arr=stems_b,
        chroma_arr=chroma_b,
    )
    # Simulate tar/rclone mtime drift across machines.
    for p in pb_colab.parent.iterdir():
        os.utime(p, (1700000000, 1700000000))

    ds_a = _base_cfg(local_root_a, use_chroma_sim=True)
    ds_b = _base_cfg(local_root_b, use_chroma_sim=True)
    ds_merged = dataclasses.replace(
        _base_cfg(colab_root_a, use_chroma_sim=True),
        extra_sources=((str(colab_root_b / "idx.json"), str(colab_root_b)),),
    )
    fake_usage = types.SimpleNamespace(free=60 * _GIB)

    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_a),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            [_make_chart("pack_a/s1", "hard", pa_local, 24, seed=1)],
            ds_a,
            include_ddcl_mert_pooled=True,
            num_workers=1,
        )

    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_b),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            [_make_chart("pack_b/s2", "expert", pb_local, 28, seed=2)],
            ds_b,
            include_ddcl_mert_pooled=True,
            num_workers=1,
        )

    # Copy standalone shards into merged cache dir (simulating Drive download).
    for src_dir in (cache_a, cache_b):
        for f in src_dir.iterdir():
            if f.suffix in (".npz", ".npy"):
                shutil.copy2(f, cache_merged / f.name)

    # Reference cold build.
    ref_charts = [
        _make_chart("pack_a/s1", "hard", pa_colab, 24, seed=1),
        _make_chart("pack_b/s2", "expert", pb_colab, 28, seed=2),
    ]
    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_ref),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            ref_charts, ds_merged, include_ddcl_mert_pooled=True, num_workers=1
        )

    # Merged build using StreamingPooledWriter (force_mmap_pooled=True) with failing audio loaders.
    merged_charts = [
        _make_chart("pack_a/s1", "hard", pa_colab, 24, seed=1),
        _make_chart("pack_b/s2", "expert", pb_colab, 28, seed=2),
    ]

    def _boom() -> np.ndarray:
        raise AssertionError("Audio loader must NOT run when all shards match")

    for ch in merged_charts:
        ch._song_audio_loader = _boom

    buf = io.StringIO()
    with (
        contextlib.redirect_stdout(buf),
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_merged),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "1",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            merged_charts,
            ds_merged,
            include_ddcl_mert_pooled=True,
            force_mmap_pooled=True,
            num_workers=2,
        )
    out_log = buf.getvalue()
    assert "incremental shard reuse:" in out_log
    assert "from=2 shard(s)" in out_log
    _assert_charts_equal(merged_charts, ref_charts, ds_merged)


def test_legacy_prefix_reuse_derives_local_sim_and_only_computes_new_songs(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(11)
    root = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    cache_ref = tmp_path / "cache_ref"
    cache_dir.mkdir()
    cache_ref.mkdir()

    mert_1 = rng.standard_normal((220, 16)).astype(np.float16)
    mert_2 = rng.standard_normal((240, 16)).astype(np.float16)
    stems_1 = np.abs(rng.standard_normal((12, 48, 36))).astype(np.float32) + 0.1
    stems_2 = np.abs(rng.standard_normal((12, 48, 36))).astype(np.float32) + 0.1
    p1 = _write_song_assets(root, "b1", "s1", mert_arr=mert_1, stems_arr=stems_1)
    p2 = _write_song_assets(root, "b2", "s2", mert_arr=mert_2, stems_arr=stems_2)

    base_prefix_cfg = _base_cfg(root, use_local_sim=False, use_drum_sim=False)
    full_cfg = _base_cfg(root, use_local_sim=True, use_drum_sim=True)
    fake_usage = types.SimpleNamespace(free=60 * _GIB)

    # Create a legacy (pre-index) prefix cache for s1 only.
    prefix_charts = [_make_chart("b1/s1", "hard", p1, 20, seed=10)]
    prefix_key = aux_disk_cache.build_cache_key(
        prefix_charts, base_prefix_cfg, motif_k=4
    )
    assert prefix_key is not None
    with mock.patch.dict(os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: "0"}):
        aux_features.precompute_selection_aux(
            prefix_charts, base_prefix_cfg, include_ddcl_mert_pooled=True, num_workers=1
        )
    _write_legacy_core_npz(
        cache_dir / f"{prefix_key}.core.npz",
        prefix_key,
        prefix_charts,
        base_prefix_cfg,
        motif_k=4,
    )
    np.save(
        cache_dir / f"{prefix_key}.pooled.npy",
        prefix_charts[0]._ddcl_mert_pooled_cache[1],  # type: ignore[index]
    )

    # Cold reference for s1 + s2 with full_cfg.
    ref_charts = [
        _make_chart("b1/s1", "hard", p1, 20, seed=10),
        _make_chart("b2/s2", "hard", p2, 22, seed=20),
    ]
    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_ref),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            ref_charts, full_cfg, include_ddcl_mert_pooled=True, num_workers=1
        )

    # Incremental run: s1 must NOT call _song_audio_loader; only s2 does!
    loads: dict[str, int] = {}
    inc_charts = [
        _make_chart("b1/s1", "hard", p1, 20, seed=10, load_counter=loads),
        _make_chart("b2/s2", "hard", p2, 22, seed=20, load_counter=loads),
    ]
    buf = io.StringIO()
    with (
        contextlib.redirect_stdout(buf),
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_dir),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            inc_charts, full_cfg, include_ddcl_mert_pooled=True, num_workers=1
        )
    assert "incremental shard reuse:" in buf.getvalue()
    assert loads.get("b1/s1", 0) == 0
    assert loads.get("b2/s2", 0) == 1
    _assert_charts_equal(inc_charts, ref_charts, full_cfg)


def test_mismatch_rejection_and_content_hash_invalidation(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(19)
    root = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # Use > 256 KiB array to exercise 5-chunk sampled _sample_file_digest branch.
    mert_big = rng.standard_normal((5000, 32)).astype(np.float16)
    stems_1 = np.abs(rng.standard_normal((12, 48, 36))).astype(np.float32) + 0.1
    p1 = _write_song_assets(root, "b", "s1", mert_arr=mert_big, stems_arr=stems_1)
    p2 = _write_song_assets(root, "b", "s2", mert_arr=mert_big, stems_arr=stems_1)
    ds_cfg = _base_cfg(root, radius=2, suffix=".muq.npy", motif_min_sim=0.5)
    fake_usage = types.SimpleNamespace(free=60 * _GIB)

    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_dir),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            [_make_chart("b/s1", "hard", p1, 20, seed=1)],
            ds_cfg,
            include_ddcl_mert_pooled=True,
            num_workers=1,
        )

    def _plan_for(
        charts: list[chart_mod.SelectionChart],
        cfg: config.SelectionDatasetConfig,
        motif_k: int = 4,
    ) -> aux_shard_reuse.ReusePlan:
        tk = aux_disk_cache.build_cache_key(charts, cfg, motif_k=motif_k) or "target"
        return aux_shard_reuse.plan_shard_reuse(
            cache_dir, tk, charts, cfg, motif_k=motif_k, need_pooled=True
        )

    ch_pair = [
        _make_chart("b/s1", "hard", p1, 20, seed=1),
        _make_chart("b/s2", "hard", p2, 22, seed=2),
    ]
    # Different audio_radius -> MERT & pooled NOT reused; drum still reusable.
    plan_r = _plan_for(ch_pair, dataclasses.replace(ds_cfg, audio_radius=4))
    assert plan_r.matches
    assert "mert_accent" not in plan_r.matches[0].mappings
    assert "pooled" not in plan_r.matches[0].mappings
    assert "drum_local_sim" in plan_r.matches[0].mappings

    # Different mert_file_suffix -> MERT/motif/pooled NOT reused.
    plan_suf = _plan_for(
        ch_pair, dataclasses.replace(ds_cfg, mert_file_suffix=".other.npy")
    )
    if plan_suf.matches:
        assert "mert_accent" not in plan_suf.matches[0].mappings
        assert "motif" not in plan_suf.matches[0].mappings
        assert "pooled" not in plan_suf.matches[0].mappings

    # Different motif_min_sim -> MERT/pooled reused, motif NOT reused.
    plan_ms = _plan_for(ch_pair, dataclasses.replace(ds_cfg, motif_min_sim=0.9))
    assert plan_ms.matches
    assert "mert_accent" in plan_ms.matches[0].mappings
    assert "pooled" in plan_ms.matches[0].mappings
    assert "motif" not in plan_ms.matches[0].mappings

    # Different n_steps -> rejected!
    ch_bad_n = [
        _make_chart("b/s1", "hard", p1, 21, seed=1),
        _make_chart("b/s2", "hard", p2, 22, seed=2),
    ]
    assert not _plan_for(ch_bad_n, ds_cfg).matches

    # Same-shape, same-size overwrite of >256 KiB .muq.npy -> MERT NOT reused!
    np.save(p1.with_name("s1.muq.npy"), mert_big + np.float16(1.0))
    plan_ow = _plan_for(ch_pair, ds_cfg)
    if plan_ow.matches:
        assert "mert_accent" not in plan_ow.matches[0].mappings
        assert "pooled" not in plan_ow.matches[0].mappings
        assert "motif" not in plan_ow.matches[0].mappings


def test_multi_corpus_shard_reuse_benchmark(tmp_path: pathlib.Path) -> None:
    """Synthetic multi-corpus benchmark: cold build vs incremental reuse of 80% songs."""
    rng = np.random.default_rng(101)
    root = tmp_path / "bench"
    cache_cold = tmp_path / "c_cold"
    cache_inc = tmp_path / "c_inc"
    cache_cold.mkdir()
    cache_inc.mkdir()

    n_old, n_new = 20, 5
    old_charts: list[chart_mod.SelectionChart] = []
    all_charts_cold: list[chart_mod.SelectionChart] = []
    all_charts_inc: list[chart_mod.SelectionChart] = []
    for i in range(n_old + n_new):
        mert = rng.standard_normal((1200, 64)).astype(np.float16)
        stems = np.abs(rng.standard_normal((32, 48, 36))).astype(np.float32) + 0.1
        p = _write_song_assets(root, f"b{i}", f"s{i}", mert_arr=mert, stems_arr=stems)
        ch_a = _make_chart(f"b{i}/s{i}", "hard", p, 120, seed=i, time_hi=11.0)
        ch_b = _make_chart(f"b{i}/s{i}", "hard", p, 120, seed=i, time_hi=11.0)
        all_charts_cold.append(ch_a)
        all_charts_inc.append(ch_b)
        if i < n_old:
            old_charts.append(
                _make_chart(f"b{i}/s{i}", "hard", p, 120, seed=i, time_hi=11.0)
            )

    ds_cfg = _base_cfg(
        root, use_local_sim=True, use_drum_sim=True, use_motif=True, motif_top_k=4
    )
    fake_usage = types.SimpleNamespace(free=60 * _GIB)

    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_inc),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            old_charts, ds_cfg, include_ddcl_mert_pooled=True, num_workers=4
        )

    t0 = time.monotonic()
    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_cold),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            all_charts_cold, ds_cfg, include_ddcl_mert_pooled=True, num_workers=4
        )
    dt_cold = time.monotonic() - t0

    t1 = time.monotonic()
    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_inc),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            all_charts_inc, ds_cfg, include_ddcl_mert_pooled=True, num_workers=4
        )
    dt_inc = time.monotonic() - t1

    print(
        f"\n[bench] cold={dt_cold:.3f}s inc(80%_reused)={dt_inc:.3f}s "
        f"speedup={dt_cold / max(dt_inc, 1e-6):.2f}x",
        flush=True,
    )
    _assert_charts_equal(all_charts_inc, all_charts_cold, ds_cfg)
