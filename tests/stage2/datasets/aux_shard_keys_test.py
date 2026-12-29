from __future__ import annotations

import dataclasses
import json
import os
import pathlib
from unittest import mock

import numpy as np

from stepcovnet.stage2 import config, constants, motif
from stepcovnet.stage2.datasets import (
    aux_disk_cache_core,
    aux_pooled_stream,
    aux_shard_keys,
    aux_shard_reuse,
)
from stepcovnet.stage2.datasets import chart as chart_mod


def _make_simple_chart(
    song_key: str,
    audio_path: pathlib.Path,
    n_steps: int = 8,
    *,
    time_lo: float = 0.0,
    time_hi: float = 0.04,
) -> chart_mod.SelectionChart:
    times = np.linspace(time_lo, time_hi, n_steps, dtype=np.float64)
    beats = times * (120.0 / 60.0)
    diffs = np.clip(np.diff(beats), 0.0, constants.MAX_DELTA_BEATS).astype(np.float32)
    dprev = np.concatenate([np.zeros(1, dtype=np.float32), diffs])
    dnext = np.concatenate([diffs, np.zeros(1, dtype=np.float32)])
    return chart_mod.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=times,
        beats=beats,
        arrow_codes=np.ones(n_steps, dtype=np.int64),
        delta_beat_prev=dprev,
        delta_beat_next=dnext,
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path=str(audio_path),
    )


def test_sample_digest_and_chroma_missing_sidecar_invalidation(
    tmp_path: pathlib.Path,
) -> None:
    # Full hash <= 256 KiB detects single interior byte change.
    small = tmp_path / "small.bin"
    raw_s = bytearray(256 * 1024)
    small.write_bytes(raw_s)
    d_small_a = aux_shard_keys._sample_file_digest(str(small))
    raw_s[123456] = 1
    small.write_bytes(raw_s)
    assert aux_shard_keys._sample_file_digest(str(small)) != d_small_a

    # Large file (> 256 KiB) uses 5 evenly-spaced 16 KiB chunks (head, 25%, 50%, 75%, tail).
    big = tmp_path / "big.bin"
    big_size = 512 * 1024
    raw_b = bytearray(big_size)
    big.write_bytes(raw_b)
    d_big_base = aux_shard_keys._sample_file_digest(str(big))
    span = big_size - aux_shard_keys._SAMPLE_HASH_CHUNK_BYTES
    for frac in range(5):
        mut = bytearray(raw_b)
        mut[(span * frac) // 4 + 7] = 0xAB
        big.write_bytes(mut)
        assert aux_shard_keys._sample_file_digest(str(big)) != d_big_base

    # Stale chroma_contour_sim reuse guard: replacing raw audio when chroma_p is None
    # and disallow_ch=False MUST invalidate chart_keys_chroma.
    audio_p = tmp_path / "song.ogg"
    audio_p.write_bytes(b"first-audio")
    ds_ch = config.SelectionDatasetConfig(
        training_index_path=str(tmp_path / "idx.json"),
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        use_chroma_contour_sim_input=True,
    )
    ch = _make_simple_chart("b/s1", audio_p)
    ch_empty = _make_simple_chart("b/s1", pathlib.Path())
    ch_empty.audio_path = ""
    with mock.patch.object(
        motif, "resolve_chroma_disk_cache_dir", return_value=None, autospec=True
    ):
        k_a = aux_shard_keys.build_chart_reuse_keys([ch], ds_ch, family="chroma")
        k_empty = aux_shard_keys.build_chart_reuse_keys(
            [ch_empty], ds_ch, family="chroma"
        )
        audio_p.write_bytes(b"replaced-audio")
        k_b = aux_shard_keys.build_chart_reuse_keys([ch], ds_ch, family="chroma")
    assert not np.array_equal(k_a, k_b)
    assert not np.array_equal(k_a, k_empty)

    # Non-existent audio path causes real _musicality_audio_cache_path() -> None.
    ch_missing = _make_simple_chart("b/s1", tmp_path / "missing_song.ogg")
    with mock.patch.object(
        motif, "resolve_chroma_disk_cache_dir", return_value=tmp_path, autospec=True
    ):
        k_mp_none = aux_shard_keys.build_chart_reuse_keys(
            [ch_missing], ds_ch, family="chroma"
        )
    assert k_mp_none.shape == (1,)


def test_plan_shard_reuse_skips_corrupt_and_bad_version_shards(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    audio_p = tmp_path / "song.ogg"
    audio_p.write_bytes(b"audio")
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path=str(tmp_path / "idx.json"),
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        use_mert_accent_input=True,
    )
    (cache_dir / "bad.core.npz").write_bytes(b"not-a-zip")
    (cache_dir / ".hidden.core.npz").write_bytes(b"skip")
    np.savez(cache_dir / "nometa.core.npz", foo=np.asarray([1]))
    np.savez(
        cache_dir / "badver.core.npz",
        cache_key=np.asarray("badver"),
        step_counts=np.asarray([8], dtype=np.int64),
        aux_index_version=np.asarray(999, dtype=np.int64),
        feature_spec_json=np.asarray(json.dumps({"version": 1})),
    )
    np.savez(
        cache_dir / "nospec.core.npz",
        cache_key=np.asarray("nospec"),
        step_counts=np.asarray([8], dtype=np.int64),
        aux_index_version=np.asarray(1, dtype=np.int64),
    )
    np.savez(
        cache_dir / "badschema.core.npz",
        cache_key=np.asarray("badschema"),
        step_counts=np.asarray([8], dtype=np.int64),
        aux_index_version=np.asarray(1, dtype=np.int64),
        feature_spec_json=np.asarray(json.dumps({"version": 99})),
    )
    ch = _make_simple_chart("b/s1", audio_p, n_steps=8)
    assert not aux_shard_reuse.plan_shard_reuse(
        cache_dir, "tk", [ch], ds_cfg, motif_k=0, need_pooled=True
    ).matches


def test_aux_disk_cache_core_new_branches(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "data"
    song_dir = root / "b" / "s1"
    song_dir.mkdir(parents=True)
    p1 = song_dir / "s1.ogg"
    p1.write_bytes(b"audio")
    np.save(song_dir / "s1.muq.npy", np.ones((40, 8), dtype=np.float16))
    np.save(song_dir / "s1.sec.npy", np.ones((25, 8), dtype=np.float16))

    # _is_poisoned_zero_sidecar early False branches.
    assert not aux_disk_cache_core._is_poisoned_zero_sidecar(
        np.zeros((0, 4), dtype=np.float32),
        total_steps=0,
        has_multi_step=False,
        allow_env="STEPCOVNET_ALLOW_MISSING_DRUM_STEMS",
        label="drum_local_sim",
    )

    # _peek_npy_first_dim missing and corrupt.
    assert (
        aux_disk_cache_core._peek_npy_first_dim(str(tmp_path / "missing.npy")) is None
    )
    corrupt = tmp_path / "corrupt.npy"
    corrupt.write_bytes(b"not-a-valid-npy")
    assert aux_disk_cache_core._peek_npy_first_dim(str(corrupt)) is None

    # peek_song_audio_n_frames: non-MERT, missing primary, secondary present & missing.
    ch = _make_simple_chart("b/s1", p1, n_steps=4)
    ds_non_mert = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MEL,
    )
    assert aux_disk_cache_core.peek_song_audio_n_frames(ch, ds_non_mert, [], "") is None
    ds_missing = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".nope.npy",
    )
    assert aux_disk_cache_core.peek_song_audio_n_frames(ch, ds_missing, [], "") is None
    ds_dual = dataclasses.replace(
        ds_missing, mert_file_suffix=".muq.npy", secondary_mert_file_suffix=".sec.npy"
    )
    assert aux_disk_cache_core.peek_song_audio_n_frames(ch, ds_dual, [], "") == 25
    ds_dual_miss = dataclasses.replace(ds_dual, secondary_mert_file_suffix=".nope.npy")
    assert aux_disk_cache_core.peek_song_audio_n_frames(ch, ds_dual_miss, [], "") == 40

    # _save_core_bundle with ONLY drum/chroma (no mert/motif flags -> 619->623).
    ds_drum_only = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MEL,
        use_drum_local_sim_input=True,
    )
    ch._drum_local_sim_cache = np.ones((4, motif.DRUM_LOCAL_SIM_DIM), dtype=np.float32)
    out_core = tmp_path / "drum_only.core.npz"
    assert aux_disk_cache_core._save_core_bundle(
        out_core,
        "drum_only",
        [ch],
        ds_drum_only,
        motif_k=0,
        step_counts=np.asarray([4], dtype=np.int64),
    )
    assert out_core.is_file()


def test_mixed_poisoned_zero_sidecar_shard_skips_zero_chart_slices(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    """Per-chart zero sidecar slices inside mixed shards must be skipped unless allowed."""
    root = tmp_path / "data"
    root.mkdir()
    p1 = root / "s1.ogg"
    p2 = root / "s2.ogg"
    p1.write_bytes(b"a")
    p2.write_bytes(b"b")
    c1 = _make_simple_chart("b/s1", p1, n_steps=4)
    c2 = _make_simple_chart("b/s2", p2, n_steps=4)
    c1._drum_local_sim_cache = np.ones((4, motif.DRUM_LOCAL_SIM_DIM), dtype=np.float32)
    c2._drum_local_sim_cache = np.zeros((4, motif.DRUM_LOCAL_SIM_DIM), dtype=np.float32)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MEL,
        use_drum_local_sim_input=True,
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    core_path = cache_dir / "mixed_drum.core.npz"
    assert aux_disk_cache_core._save_core_bundle(
        core_path,
        "mixed_drum",
        [c1, c2],
        ds_cfg,
        motif_k=0,
        step_counts=np.asarray([4, 4], dtype=np.int64),
    )

    # Without allow env var: non-zero chart 0 is reused, all-zero multi-step chart 1 skipped.
    monkeypatch.delenv("STEPCOVNET_ALLOW_MISSING_DRUM_STEMS", raising=False)
    t1 = _make_simple_chart("b/s1", p1, n_steps=4)
    t2 = _make_simple_chart("b/s2", p2, n_steps=4)
    plan = aux_shard_reuse.plan_shard_reuse(
        cache_dir,
        "target",
        [t1, t2],
        ds_cfg,
        motif_k=0,
        need_pooled=False,
    )
    rep = aux_shard_reuse.apply_shard_reuse(plan, [t1, t2], ds_cfg, motif_k=0)
    assert rep.counts["drum_local_sim"] == 1
    assert t1._drum_local_sim_cache is not None
    assert t2._drum_local_sim_cache is None

    # With allow env var: both charts copy cleanly.
    monkeypatch.setenv("STEPCOVNET_ALLOW_MISSING_DRUM_STEMS", "1")
    t1b = _make_simple_chart("b/s1", p1, n_steps=4)
    t2b = _make_simple_chart("b/s2", p2, n_steps=4)
    rep_allow = aux_shard_reuse.apply_shard_reuse(plan, [t1b, t2b], ds_cfg, motif_k=0)
    assert rep_allow.counts["drum_local_sim"] == 2
    assert t2b._drum_local_sim_cache is not None


def test_corrupt_indexed_shard_metadata_skipped_without_crash(
    tmp_path: pathlib.Path,
) -> None:
    """Corrupt version, non-dict/null/bool spec, wrong key dtype, or float counts are ignored."""
    root = tmp_path / "data"
    root.mkdir()
    p1 = root / "s1.ogg"
    p1.write_bytes(b"a")
    np.save(root / "s1.muq.npy", np.ones((20, 8), dtype=np.float32))
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=1,
        use_mert_accent_input=True,
        use_drum_local_sim_input=True,
    )
    ch = _make_simple_chart("b/s1", p1, n_steps=4)
    spec_ok = json.dumps(aux_shard_keys.build_feature_spec_payload(ds_cfg, motif_k=0))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # 1. Float step_counts
    np.savez(
        cache_dir / "bad_float_counts.core.npz",
        cache_key=np.asarray("k1"),
        step_counts=np.asarray([4.5], dtype=np.float32),
    )
    # 2. Non-integer aux_index_version
    np.savez(
        cache_dir / "bad_ver_dtype.core.npz",
        cache_key=np.asarray("k2"),
        step_counts=np.asarray([4], dtype=np.int64),
        aux_index_version=np.asarray([1.0], dtype=np.float32),
        feature_spec_json=np.asarray(spec_ok),
    )
    # 3. Non-dict JSON spec
    np.savez(
        cache_dir / "bad_spec_list.core.npz",
        cache_key=np.asarray("k3"),
        step_counts=np.asarray([4], dtype=np.int64),
        aux_index_version=np.asarray(1, dtype=np.int32),
        feature_spec_json=np.asarray("[]"),
    )
    # 4. Null and bool spec versions
    for name, payload in (
        ("bad_spec_null", '{"version": null}'),
        ("bad_spec_bool", '{"version": true}'),
    ):
        np.savez(
            cache_dir / f"{name}.core.npz",
            cache_key=np.asarray(name),
            step_counts=np.asarray([4], dtype=np.int64),
            aux_index_version=np.asarray(1, dtype=np.int32),
            feature_spec_json=np.asarray(payload),
        )
    # 5. Wrong chart_keys dtype (int64 / U64 instead of S64)
    np.savez(
        cache_dir / "bad_key_dtype.core.npz",
        cache_key=np.asarray("k6"),
        step_counts=np.asarray([4], dtype=np.int64),
        aux_index_version=np.asarray(1, dtype=np.int32),
        feature_spec_json=np.asarray(spec_ok),
        chart_keys_mert=np.asarray([123456789], dtype=np.int64),
        chart_keys_drum=np.asarray(["x" * 64], dtype="U64"),
        mert_accent=np.zeros((4, motif.MERT_ACCENT_DIM), dtype=np.float32),
        drum_local_sim=np.zeros((4, motif.DRUM_LOCAL_SIM_DIM), dtype=np.float32),
    )

    plan = aux_shard_reuse.plan_shard_reuse(
        cache_dir,
        "target",
        [ch],
        ds_cfg,
        motif_k=0,
        need_pooled=False,
    )
    assert plan.matches == []


def test_pooled_header_payload_validation_and_fallback_to_older_shard(
    tmp_path: pathlib.Path,
) -> None:
    """Truncated/negative/zero-inner-dim .pooled.npy fails validation and falls back."""
    # Truncated v1 header (zero payload bytes)
    trunc = tmp_path / "trunc.pooled.npy"
    with trunc.open("wb") as fh:
        np.lib.format.write_array_header_1_0(
            fh, {"descr": "<f2", "fortran_order": False, "shape": (4, 2, 8)}
        )
    assert aux_shard_keys.read_pooled_header(trunc) == ((4, 2, 8), np.dtype(np.float16))
    assert aux_shard_keys.read_pooled_header(trunc, require_payload=True) is None
    assert not aux_shard_keys.pooled_header_valid(
        trunc, total_steps=4, expected_dtype=np.dtype(np.float16)
    )

    # Negative dim in header
    neg = tmp_path / "neg.pooled.npy"
    with neg.open("wb") as fh:
        np.lib.format.write_array_header_1_0(
            fh, {"descr": "<f2", "fortran_order": False, "shape": (-1, 2, 8)}
        )
    assert aux_shard_keys.read_pooled_header(neg, require_payload=True) is None

    # Zero inner dim with valid 0-byte payload
    zero_inner = tmp_path / "zero_inner.pooled.npy"
    np.save(zero_inner, np.zeros((4, 2, 0), dtype=np.float16))
    assert not aux_shard_keys.pooled_header_valid(
        zero_inner, total_steps=4, expected_dtype=np.dtype(np.float16)
    )

    # Truncated newer shard falls through to valid older shard during planning.
    root = tmp_path / "data"
    root.mkdir()
    p1 = root / "s1.ogg"
    p1.write_bytes(b"a")
    np.save(root / "s1.muq.npy", np.ones((20, 8), dtype=np.float32))
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=1,
    )
    ch = _make_simple_chart("b/s1", p1, n_steps=4)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    spec_json = json.dumps(aux_shard_keys.build_feature_spec_payload(ds_cfg, motif_k=0))
    mert_keys = aux_shard_keys.build_chart_reuse_keys([ch], ds_cfg, family="mert")
    old_core = cache_dir / "old_good.core.npz"
    new_core = cache_dir / "new_trunc.core.npz"
    for core_p, key in ((old_core, "old_good"), (new_core, "new_trunc")):
        np.savez(
            core_p,
            cache_key=np.asarray(key),
            step_counts=np.asarray([4], dtype=np.int64),
            aux_index_version=np.asarray(1, dtype=np.int32),
            feature_spec_json=np.asarray(spec_json),
            chart_keys_mert=mert_keys,
        )
    np.save(cache_dir / "old_good.pooled.npy", np.ones((4, 2, 8), dtype=np.float16))
    with (cache_dir / "new_trunc.pooled.npy").open("wb") as fh:
        np.lib.format.write_array_header_1_0(
            fh, {"descr": "<f2", "fortran_order": False, "shape": (4, 2, 8)}
        )
    os.utime(old_core, (1000, 1000))
    os.utime(new_core, (2000, 2000))

    plan = aux_shard_reuse.plan_shard_reuse(
        cache_dir,
        "target",
        [ch],
        ds_cfg,
        motif_k=0,
        need_pooled=True,
    )
    assert len(plan.matches) == 1
    assert plan.matches[0].core_path == old_core
    assert plan.matches[0].use_pooled is True


def test_cross_shard_local_sim_no_double_count_and_rejected_pooled_write(
    tmp_path: pathlib.Path,
) -> None:
    """Skip pooled local_sim derivation when planned from another shard or write fails."""
    root = tmp_path / "data"
    root.mkdir()
    p1 = root / "s1.ogg"
    p1.write_bytes(b"a")
    np.save(root / "s1.muq.npy", np.ones((20, 8), dtype=np.float32))
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=1,
        use_local_audio_sim_input=True,
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # Newer shard: pooled only (no local_audio_sim.npy). Older shard: local_audio_sim.npy.
    ch_src = _make_simple_chart("b/s1", p1, n_steps=4)
    spec_json = json.dumps(aux_shard_keys.build_feature_spec_payload(ds_cfg, motif_k=0))
    mert_keys = aux_shard_keys.build_chart_reuse_keys([ch_src], ds_cfg, family="mert")
    new_core = cache_dir / "newer_pooled.core.npz"
    np.savez(
        new_core,
        cache_key=np.asarray("newer_pooled"),
        step_counts=np.asarray([4], dtype=np.int64),
        aux_index_version=np.asarray(1, dtype=np.int32),
        feature_spec_json=np.asarray(spec_json),
        chart_keys_mert=mert_keys,
    )
    np.save(cache_dir / "newer_pooled.pooled.npy", np.ones((4, 2, 8), dtype=np.float16))
    ch_old = _make_simple_chart("b/s1", p1, n_steps=4)
    lsim_expected = np.full((4, motif.LOCAL_AUDIO_SIM_DIM), 0.25, dtype=np.float32)
    ch_old._local_audio_sim_cache = (1, lsim_expected)
    old_core = cache_dir / "older_lsim.core.npz"
    assert aux_disk_cache_core._save_core_bundle(
        old_core,
        "older_lsim",
        [ch_old],
        ds_cfg,
        motif_k=0,
        step_counts=np.asarray([4], dtype=np.int64),
    )
    os.utime(old_core, (1000, 1000))
    os.utime(new_core, (2000, 2000))

    ch_tgt = _make_simple_chart("b/s1", p1, n_steps=4)
    plan = aux_shard_reuse.plan_shard_reuse(
        cache_dir,
        "target",
        [ch_tgt],
        ds_cfg,
        motif_k=0,
        need_pooled=True,
    )
    rep = aux_shard_reuse.apply_shard_reuse(plan, [ch_tgt], ds_cfg, motif_k=0)
    assert rep.counts["pooled"] == 1
    assert rep.counts["local_audio_sim"] == 1
    assert ch_tgt._local_audio_sim_cache is not None
    np.testing.assert_allclose(ch_tgt._local_audio_sim_cache[1], lsim_expected)

    # Rejected streaming pooled write must NOT leave derived local_audio_sim cached.
    ch_rej = _make_simple_chart("b/s1", p1, n_steps=4)
    match_only_pooled = aux_shard_reuse.ShardMatch(
        core_path=new_core,
        pooled_path=cache_dir / "newer_pooled.pooled.npy",
        mode="indexed",
        src_step_counts=np.asarray([4], dtype=np.int64),
        mappings={"pooled": [(0, 0)]},
        use_pooled=True,
    )
    rej_plan = aux_shard_reuse.ReusePlan(
        matches=[match_only_pooled],
        protected_paths=(new_core, cache_dir / "newer_pooled.pooled.npy"),
    )
    writer = aux_pooled_stream.StreamingPooledWriter(
        tmp_path,
        "stream",
        [ch_rej],
        ds_cfg,
        force_mmap_pooled=True,
    )
    # Seed wrong tail_shape so write_chart rejects (2, 8) slice cleanly.
    writer._mode = "stream"
    writer._tail_shape = (2, 4)
    writer._mm = np.zeros((4, 2, 4), dtype=np.float16)  # type: ignore[assignment]
    rep_rej = aux_shard_reuse.apply_shard_reuse(
        rej_plan, [ch_rej], ds_cfg, motif_k=0, pooled_writer=writer
    )
    assert rep_rej.counts["pooled"] == 0
    assert rep_rej.counts["local_audio_sim"] == 0
    assert ch_rej._local_audio_sim_cache is None

    # StreamingPooledWriter 0-row np.memmap copy safety when _mode is None.
    mm_file = tmp_path / "zero_mm.npy"
    np.save(mm_file, np.zeros((2, 2, 4), dtype=np.float16))
    mm_arr = np.load(mm_file, mmap_mode="r")
    ch_zero = _make_simple_chart("b/s1", p1, n_steps=0)
    w_zero = aux_pooled_stream.StreamingPooledWriter(
        tmp_path,
        "zero_out",
        [ch_zero],
        ds_cfg,
    )
    w_zero.write_chart(0, mm_arr[0:0])
    assert ch_zero._ddcl_mert_pooled_cache is not None
    assert not isinstance(ch_zero._ddcl_mert_pooled_cache[1], np.memmap)
    if getattr(mm_arr, "_mmap", None) is not None:
        mm_arr._mmap.close()  # type: ignore[attr-defined]


def test_mert_reuse_keys_ignore_missing_raw_audio_and_invalidate_sidecar_or_mel(
    tmp_path: pathlib.Path,
) -> None:
    """Colab VMs omit raw .ogg/.mp3 under MERT; keys must match via sidecar only."""
    root = tmp_path / "data"
    root.mkdir()
    audio_p = root / "song.ogg"
    audio_p.write_bytes(b"local-raw-audio-bytes")
    muq_p = root / "song.muq.npy"
    np.save(muq_p, np.ones((24, 8), dtype=np.float16))

    ds_mert = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=1,
        use_mert_accent_input=True,
    )
    ch_local = _make_simple_chart("b/song", audio_p, n_steps=4)
    ch_local_b = dataclasses.replace(ch_local, difficulty="challenge")
    k_with_raw = aux_shard_keys.build_chart_reuse_keys(
        [ch_local, ch_local_b], ds_mert, family="mert"
    )[:1]

    # Save an indexed shard locally while raw .ogg exists, then remove raw .ogg
    # (exact Colab __meta state) and verify 100% shard reuse + key parity.
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    accent = np.full((4, motif.MERT_ACCENT_DIM), 0.75, dtype=np.float32)
    ch_local._mert_accent_cache = (1, accent)
    assert aux_disk_cache_core._save_core_bundle(
        cache_dir / "local_shard.core.npz",
        "local_shard",
        [ch_local],
        ds_mert,
        motif_k=0,
        step_counts=np.asarray([4], dtype=np.int64),
    )

    audio_p.unlink()
    ch_colab = _make_simple_chart("b/song", audio_p, n_steps=4)
    k_without_raw = aux_shard_keys.build_chart_reuse_keys(
        [ch_colab], ds_mert, family="mert"
    )
    assert np.array_equal(k_with_raw, k_without_raw)

    plan = aux_shard_reuse.plan_shard_reuse(
        cache_dir, "colab_target", [ch_colab], ds_mert, motif_k=0, need_pooled=False
    )
    rep = aux_shard_reuse.apply_shard_reuse(plan, [ch_colab], ds_mert, motif_k=0)
    assert rep.counts["mert_accent"] == 1
    assert ch_colab._mert_accent_cache is not None
    np.testing.assert_allclose(ch_colab._mert_accent_cache[1], accent)

    # Mutating or deleting the .muq.npy sidecar MUST invalidate MERT reuse.
    np.save(muq_p, np.full((24, 8), 2.0, dtype=np.float16))
    k_mut_sidecar = aux_shard_keys.build_chart_reuse_keys(
        [ch_colab], ds_mert, family="mert"
    )
    assert not np.array_equal(k_with_raw, k_mut_sidecar)

    # Dual-SSL secondary sidecar mutation MUST invalidate MERT reuse key.
    sec_p = root / "song.mert.npy"
    np.save(sec_p, np.ones((24, 8), dtype=np.float16))
    ds_dual = dataclasses.replace(ds_mert, secondary_mert_file_suffix=".mert.npy")
    k_dual_v1 = aux_shard_keys.build_chart_reuse_keys(
        [ch_colab], ds_dual, family="mert"
    )
    np.save(sec_p, np.full((24, 8), 3.0, dtype=np.float16))
    k_dual_v2 = aux_shard_keys.build_chart_reuse_keys(
        [ch_colab], ds_dual, family="mert"
    )
    assert not np.array_equal(k_dual_v1, k_dual_v2)

    # Deleting primary sidecar must NOT match a shard built with the sidecar present.
    muq_p.unlink()
    ch_missing_sidecar = _make_simple_chart("b/song", audio_p, n_steps=4)
    plan_missing = aux_shard_reuse.plan_shard_reuse(
        cache_dir,
        "colab_missing",
        [ch_missing_sidecar],
        ds_mert,
        motif_k=0,
        need_pooled=False,
    )
    assert plan_missing.matches == []

    # Non-MERT (e.g. mel) still reads raw audio and MUST invalidate on raw audio edits.
    ds_mel = dataclasses.replace(ds_mert, audio_feature_type=constants.AUDIO_TYPE_MEL)
    audio_p.write_bytes(b"mel-audio-v1")
    k_mel_v1 = aux_shard_keys.build_chart_reuse_keys([ch_colab], ds_mel, family="mert")
    audio_p.write_bytes(b"mel-audio-v2")
    k_mel_v2 = aux_shard_keys.build_chart_reuse_keys([ch_colab], ds_mel, family="mert")
    assert not np.array_equal(k_mel_v1, k_mel_v2)
