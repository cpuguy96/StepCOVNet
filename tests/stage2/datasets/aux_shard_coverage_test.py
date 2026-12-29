from __future__ import annotations

import dataclasses
import io
import json
import os
import pathlib
import types
import typing
from unittest import mock

import numpy as np
import pytest

from stepcovnet.stage2 import config, constants, motif
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_disk_cache_core,
    aux_features,
    aux_pooled_stream,
    aux_shard_keys,
    aux_shard_reuse,
)
from stepcovnet.stage2.datasets import chart as chart_mod

_GIB = 1024 * 1024 * 1024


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


def test_aux_shard_keys_edge_branches(tmp_path: pathlib.Path) -> None:
    song_dir = tmp_path / "b" / "s1"
    song_dir.mkdir(parents=True)
    audio_p = song_dir / "s1.ogg"
    audio_p.write_bytes(b"audio")
    np.save(song_dir / "s1.muq.npy", np.ones((20, 8), dtype=np.float16))
    np.save(song_dir / "s1.sec.npy", np.full((20, 8), 2.0, dtype=np.float16))
    cache_dir = tmp_path / "mcache"
    cache_dir.mkdir()

    # _sample_file_digest OSError during open() falls back cleanly.
    with mock.patch.object(
        pathlib.Path, "open", side_effect=OSError("perm"), autospec=True
    ):
        assert aux_shard_keys._sample_file_digest(str(audio_p)) == ("s1.ogg", None, "")

    # read_pooled_header OSError on open() returns None.
    with mock.patch.object(
        pathlib.Path, "open", side_effect=OSError("perm"), autospec=True
    ):
        assert aux_shard_keys.read_pooled_header(song_dir / "s1.muq.npy") is None

    # secondary_mert_file_suffix produces distinct key vs single MERT.
    ch = _make_simple_chart("b/s1", audio_p)
    ds_single = config.SelectionDatasetConfig(
        training_index_path=str(tmp_path / "idx.json"),
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    ds_dual = dataclasses.replace(ds_single, secondary_mert_file_suffix=".sec.npy")
    k_single = aux_shard_keys.build_chart_reuse_keys([ch], ds_single, family="mert")
    k_dual = aux_shard_keys.build_chart_reuse_keys([ch], ds_dual, family="mert")
    assert not np.array_equal(k_single, k_dual)

    # chroma family fallback via musicality_audio disk cache (present and absent).
    with mock.patch.object(
        motif, "resolve_chroma_disk_cache_dir", return_value=cache_dir, autospec=True
    ):
        k_ch_mc = aux_shard_keys.build_chart_reuse_keys(
            [ch], ds_single, family="chroma"
        )
    with mock.patch.object(
        motif, "resolve_chroma_disk_cache_dir", return_value=None, autospec=True
    ):
        k_ch_no = aux_shard_keys.build_chart_reuse_keys(
            [ch], ds_single, family="chroma"
        )
    assert k_ch_mc.shape == (1,) and k_ch_no.shape == (1,)

    # OOB derive_local_audio_sim_from_pooled reuses oob_audio_state across charts of same song.
    ch_a = _make_simple_chart("b/s1", audio_p, n_steps=4, time_lo=0.0, time_hi=0.25)
    ch_b = _make_simple_chart("b/s1", audio_p, n_steps=4, time_lo=0.0, time_hi=0.25)
    loads = {"n": 0}

    def _loader() -> np.ndarray:
        loads["n"] += 1
        return np.ones((20, 8), dtype=np.float16)

    ch_a._song_audio_loader = _loader
    ch_b._song_audio_loader = _loader
    oob_state: dict[str, object] = {"song_key": None, "song_aud": None}
    pooled = np.ones((4, 2, 8), dtype=np.float16)
    aux_shard_keys.derive_local_audio_sim_from_pooled(
        ch_a,
        pooled,
        dataset_config=ds_single,
        candidate_roots=[],
        mirror_root="",
        n_frames_by_song={},
        oob_audio_state=oob_state,
    )
    aux_shard_keys.derive_local_audio_sim_from_pooled(
        ch_b,
        pooled,
        dataset_config=ds_single,
        candidate_roots=[],
        mirror_root="",
        n_frames_by_song={},
        oob_audio_state=oob_state,
    )
    assert loads["n"] == 1


def test_aux_shard_reuse_rejection_and_error_recovery_branches(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    song_dir = root / "b" / "s1"
    song_dir.mkdir(parents=True)
    p1 = song_dir / "s1.ogg"
    p1.write_bytes(b"audio")
    np.save(song_dir / "s1.muq.npy", np.ones((40, 8), dtype=np.float16))
    p2 = root / "b" / "s2" / "s2.ogg"
    p2.parent.mkdir(parents=True)
    p2.write_bytes(b"audio2")
    np.save(p2.with_name("s2.muq.npy"), np.ones((40, 8), dtype=np.float16))

    ds_cfg = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=2,
        audio_cache_dtype="float16",
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=True,
        use_chroma_contour_sim_input=True,
        use_motif_input=True,
        motif_version=3,
        motif_top_k=2,
        mirror_augment=False,
    )
    ch1 = _make_simple_chart("b/s1", p1, n_steps=6, time_lo=0.05, time_hi=0.25)
    ch2 = _make_simple_chart("b/s2", p2, n_steps=6, time_lo=0.05, time_hi=0.25)

    # 1. Legacy prefix mismatch cases: bad stem, wrong key, equal len, intermediate cfg.
    bad_stem = cache_dir / "wrongstem.core.npz"
    np.savez(
        bad_stem,
        cache_key=np.asarray("other"),
        step_counts=np.asarray([6], dtype=np.int64),
    )
    bad_key_name = "deadbeef"
    bad_key_p = cache_dir / f"{bad_key_name}.core.npz"
    np.savez(
        bad_key_p,
        cache_key=np.asarray(bad_key_name),
        step_counts=np.asarray([6], dtype=np.int64),
    )
    # Matching stem/key for len == len(charts) must NOT trigger prefix match.
    eq_key = aux_disk_cache.build_cache_key([ch1, ch2], ds_cfg, motif_k=2)
    assert eq_key is not None
    np.savez(
        cache_dir / f"{eq_key}.core.npz",
        cache_key=np.asarray(eq_key),
        step_counts=np.asarray([6, 6], dtype=np.int64),
    )
    assert not aux_shard_reuse.plan_shard_reuse(
        cache_dir, "target_other", [ch1, ch2], ds_cfg, motif_k=2, need_pooled=True
    ).matches

    # 2. _copy_core_arrays shape mismatch + corrupt zip recovery.
    bad_shape_p = cache_dir / "badshape.core.npz"
    np.savez(
        bad_shape_p,
        mert_accent=np.zeros((2, motif.MERT_ACCENT_DIM), dtype=np.float32),
        motif_cand_idx=np.zeros((2, 2), dtype=np.int64),
        motif_cand_sim=np.zeros((2, 2), dtype=np.float32),
        motif_cand_beat_lag=np.zeros((2, 2), dtype=np.float32),
    )
    sm_shape = aux_shard_reuse.ShardMatch(
        core_path=bad_shape_p,
        pooled_path=cache_dir / "missing.pooled.npy",
        mode="indexed",
        src_step_counts=np.asarray([6], dtype=np.int64),
        mappings={"mert_accent": [(0, 0)], "motif": [(0, 0)]},
        use_pooled=False,
    )
    counts: dict[str, int] = dict.fromkeys(aux_shard_reuse._ARTIFACT_NAMES, 0)
    assert not aux_shard_reuse._copy_core_arrays(
        sm_shape,
        [ch1],
        src_offsets=np.asarray([0, 6], dtype=np.int64),
        total_src_steps=6,
        has_multi_step=True,
        r_cfg=2,
        m_key=aux_disk_cache_core._motif_cache_key(ds_cfg, 2),
        motif_k=2,
        counts=counts,
    )
    corrupt_p = cache_dir / "corrupt.core.npz"
    corrupt_p.write_bytes(b"corrupt")
    sm_corrupt = dataclasses.replace(sm_shape, core_path=corrupt_p)
    assert not aux_shard_reuse._copy_core_arrays(
        sm_corrupt,
        [ch1],
        src_offsets=np.asarray([0, 6], dtype=np.int64),
        total_src_steps=6,
        has_multi_step=True,
        r_cfg=2,
        m_key=aux_disk_cache_core._motif_cache_key(ds_cfg, 2),
        motif_k=2,
        counts=counts,
    )

    # 3. apply_shard_reuse handles pooled OSError cleanly AND RAM-mode StreamingPooledWriter.
    good_pooled = cache_dir / "good.pooled.npy"
    np.save(good_pooled, np.ones((6, 2, 8), dtype=np.float16))
    sm_pooled_ram = aux_shard_reuse.ShardMatch(
        core_path=bad_shape_p,
        pooled_path=good_pooled,
        mode="indexed",
        src_step_counts=np.asarray([6], dtype=np.int64),
        mappings={"pooled": [(0, 0)]},
        use_pooled=True,
    )
    with (
        mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "0"}),
        aux_pooled_stream.StreamingPooledWriter(
            cache_dir, "ram_w", [ch1], ds_cfg, force_mmap_pooled=False
        ) as writer,
    ):
        rep = aux_shard_reuse.apply_shard_reuse(
            aux_shard_reuse.ReusePlan(matches=[sm_pooled_ram], protected_paths=()),
            [ch1],
            ds_cfg,
            motif_k=2,
            pooled_writer=writer,
        )
        assert rep.counts["pooled"] == 1
        assert ch1._ddcl_mert_pooled_cache is not None
        assert not isinstance(ch1._ddcl_mert_pooled_cache[1], np.memmap)

    sm_pooled_err = dataclasses.replace(
        sm_pooled_ram, pooled_path=cache_dir / "gone.pooled.npy"
    )
    rep_err = aux_shard_reuse.apply_shard_reuse(
        aux_shard_reuse.ReusePlan(matches=[sm_pooled_err], protected_paths=()),
        [ch1],
        ds_cfg,
        motif_k=2,
    )
    assert not rep_err.reused_any

    # 4. aux_features logs nothing when plan has matches but apply_shard_reuse reuses 0.
    ch1_f = _make_simple_chart("b/s1", p1, n_steps=6, time_lo=0.05, time_hi=0.25)
    ch1_f._song_audio_loader = lambda: np.ones((40, 8), dtype=np.float16)
    ds_no_side = dataclasses.replace(
        ds_cfg,
        use_drum_local_sim_input=False,
        use_chroma_contour_sim_input=False,
    )
    fake_plan = aux_shard_reuse.ReusePlan(matches=[sm_corrupt], protected_paths=())
    fake_usage = types.SimpleNamespace(free=60 * _GIB)
    buf = io.StringIO()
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
        mock.patch.object(
            aux_shard_reuse, "plan_shard_reuse", return_value=fake_plan, autospec=True
        ),
        mock.patch("sys.stdout", buf),
    ):
        aux_features.precompute_selection_aux(
            [ch1_f], ds_no_side, include_ddcl_mert_pooled=True, num_workers=1
        )
    assert "incremental shard reuse:" not in buf.getvalue()

    # 5. _needed_map handles already-indexed empty shard spec gracefully.
    spec_str = json.dumps(
        aux_shard_keys.build_feature_spec_payload(ds_no_side, motif_k=2)
    )
    mert_keys = aux_shard_keys.build_chart_reuse_keys([ch1], ds_no_side, family="mert")
    # Put bad pooled shape so _pooled_header_valid returns False; also mismatch motif keys.
    np.save(cache_dir / "idx_nopool.pooled.npy", np.zeros((3, 2, 8), dtype=np.float16))
    np.savez(
        cache_dir / "idx_nopool.core.npz",
        cache_key=np.asarray("idx_nopool"),
        step_counts=np.asarray([6], dtype=np.int64),
        aux_index_version=np.asarray(1, dtype=np.int64),
        feature_spec_json=np.asarray(spec_str),
        chart_keys_mert=mert_keys,
        mert_accent=np.zeros((6, motif.MERT_ACCENT_DIM), dtype=np.float32),
    )
    ch_plan = _make_simple_chart("b/s1", p1, n_steps=6, time_lo=0.05, time_hi=0.25)
    plan_np = aux_shard_reuse.plan_shard_reuse(
        cache_dir, "other_t", [ch_plan], ds_no_side, motif_k=2, need_pooled=True
    )
    assert plan_np.matches
    assert "mert_accent" in plan_np.matches[0].mappings
    assert "pooled" not in plan_np.matches[0].mappings
    assert "motif" not in plan_np.matches[0].mappings


def test_shard_keys_and_reuse_exact_branch_coverage(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    song_dir = root / "b" / "s1"
    song_dir.mkdir(parents=True)
    p1 = song_dir / "s1.ogg"
    p1.write_bytes(b"audio")
    p2 = root / "b" / "s2" / "s2.ogg"
    p2.parent.mkdir(parents=True)
    p2.write_bytes(b"audio2")
    np.save(song_dir / "s1.muq.npy", np.ones((40, 8), dtype=np.float16))
    np.save(p2.with_name("s2.muq.npy"), np.ones((40, 8), dtype=np.float16))

    ds_cfg = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=2,
        audio_cache_dtype="float16",
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=True,
        use_chroma_contour_sim_input=True,
        use_motif_input=True,
        motif_version=3,
        motif_top_k=2,
        mirror_augment=False,
    )
    ch1 = _make_simple_chart("b/s1", p1, n_steps=6, time_lo=0.05, time_hi=0.25)
    ch2 = _make_simple_chart("b/s2", p2, n_steps=6, time_lo=0.05, time_hi=0.25)

    # read_pooled_header: magic (3, 0) returns None; v1 & v2 work; missing/bad return None.
    v3_npy = tmp_path / "v3.npy"
    v3_npy.write_bytes(b"\x93NUMPY\x03\x00\x00\x00\x00\x00{}")
    assert aux_shard_keys.read_pooled_header(v3_npy) is None
    assert aux_shard_keys.read_pooled_header(tmp_path / "missing.npy") is None
    bad_npy = tmp_path / "bad_magic.npy"
    bad_npy.write_bytes(b"NOPE1234567890")
    assert aux_shard_keys.read_pooled_header(bad_npy) is None
    np.save(tmp_path / "v1.npy", np.zeros((4, 2, 2), dtype=np.float16))
    assert aux_shard_keys.read_pooled_header(tmp_path / "v1.npy") == (
        (4, 2, 2),
        np.dtype(np.float16),
    )
    v2_npy = tmp_path / "v2.npy"
    with v2_npy.open("wb") as fh:
        np.lib.format.write_array_header_2_0(
            fh, {"descr": "<f2", "fortran_order": False, "shape": (4, 2, 2)}
        )
    assert aux_shard_keys.read_pooled_header(v2_npy) == (
        (4, 2, 2),
        np.dtype(np.float16),
    )

    # derive_local_audio_sim_from_pooled: n_steps==0, r_cfg<1, truly OOB w/ None state,
    # song_aud=None, and n_frames=None with all steps in-bounds.
    ch_zero = _make_simple_chart("b/s1", p1, n_steps=0)
    out_z = aux_shard_keys.derive_local_audio_sim_from_pooled(
        ch_zero,
        np.zeros((0, 2, 8), dtype=np.float16),
        dataset_config=ds_cfg,
        candidate_roots=[],
        mirror_root="",
        n_frames_by_song={},
    )
    assert out_z.shape == (0, motif.LOCAL_AUDIO_SIM_DIM)

    ch_r0 = _make_simple_chart("b/s1", p1, n_steps=4, time_lo=0.05, time_hi=0.10)
    out_r0 = aux_shard_keys.derive_local_audio_sim_from_pooled(
        ch_r0,
        np.ones((4, 2, 8), dtype=np.float16),
        dataset_config=dataclasses.replace(ds_cfg, audio_radius=0),
        candidate_roots=[],
        mirror_root="",
        n_frames_by_song={},
    )
    assert out_r0.shape == (4, motif.LOCAL_AUDIO_SIM_DIM)

    ch_oob = _make_simple_chart("b/s1", p1, n_steps=4, time_lo=0.05, time_hi=0.35)
    ch_oob._song_audio_loader = lambda: np.ones((20, 8), dtype=np.float16)
    aux_shard_keys.derive_local_audio_sim_from_pooled(
        ch_oob,
        np.ones((4, 2, 8), dtype=np.float16),
        dataset_config=ds_cfg,
        candidate_roots=[],
        mirror_root="",
        n_frames_by_song={"b/s1": 20},
        oob_audio_state=None,
    )
    ch_none_aud = _make_simple_chart("b/s1", p1, n_steps=4, time_lo=0.05, time_hi=0.10)
    ch_none_aud._song_audio_loader = typing.cast(typing.Any, lambda: None)
    aux_shard_keys.derive_local_audio_sim_from_pooled(
        ch_none_aud,
        np.ones((4, 2, 8), dtype=np.float16),
        dataset_config=ds_cfg,
        candidate_roots=[],
        mirror_root="",
        n_frames_by_song={"b/s1": None},
        oob_audio_state=None,
    )
    ch_inb_none_nf = _make_simple_chart(
        "b/s1", p1, n_steps=4, time_lo=0.05, time_hi=0.10
    )
    ch_inb_none_nf._song_audio_loader = lambda: np.ones((100, 8), dtype=np.float16)
    aux_shard_keys.derive_local_audio_sim_from_pooled(
        ch_inb_none_nf,
        np.ones((4, 2, 8), dtype=np.float16),
        dataset_config=ds_cfg,
        candidate_roots=[],
        mirror_root="",
        n_frames_by_song={"b/s1": None},
        oob_audio_state=None,
    )

    # plan_shard_reuse rejects negative & 2D step_counts, corrupt headers, bad key shapes.
    spec_str = json.dumps(aux_shard_keys.build_feature_spec_payload(ds_cfg, motif_k=2))
    np.savez(
        cache_dir / "neg_sc.core.npz",
        cache_key=np.asarray("neg_sc"),
        step_counts=np.asarray([-1], dtype=np.int64),
    )
    np.savez(
        cache_dir / "2d_sc.core.npz",
        cache_key=np.asarray("2d_sc"),
        step_counts=np.asarray([[6]], dtype=np.int64),
    )
    np.savez(
        cache_dir / "bad_keys.core.npz",
        cache_key=np.asarray("bad_keys"),
        step_counts=np.asarray([6], dtype=np.int64),
        aux_index_version=np.asarray(1, dtype=np.int64),
        feature_spec_json=np.asarray(spec_str),
        chart_keys_mert=np.asarray([b"a", b"b"], dtype="S64"),
        chart_keys_drum=np.asarray([b"a", b"b"], dtype="S64"),
        chart_keys_chroma=np.asarray([b"a", b"b"], dtype="S64"),
        mert_accent=np.zeros((6, motif.MERT_ACCENT_DIM), dtype=np.float32),
        drum_local_sim=np.zeros((6, motif.DRUM_LOCAL_SIM_DIM), dtype=np.float32),
        chroma_contour_sim=np.zeros(
            (6, motif.CHROMA_CONTOUR_SIM_DIM), dtype=np.float32
        ),
    )
    assert not aux_shard_reuse.plan_shard_reuse(
        cache_dir, "t", [ch1], ds_cfg, motif_k=2, need_pooled=True
    ).matches
    # _pooled_header_valid with missing file returns False.
    assert not aux_shard_keys.pooled_header_valid(
        tmp_path / "nope.pooled.npy", total_steps=6, expected_dtype=np.dtype(np.float16)
    )

    # Legacy prefix: no local/drum/chroma flags, missing zip members, already-populated,
    # invalid pooled header, and pooled indices >= k_prefix.
    ds_minimal = dataclasses.replace(
        ds_cfg,
        use_local_audio_sim_input=False,
        use_drum_local_sim_input=False,
        use_chroma_contour_sim_input=False,
    )
    min_key = aux_disk_cache_core.build_cache_key([ch1], ds_minimal, motif_k=2)
    assert min_key is not None
    # Save core without mert_accent/motif members to test zip-member presence guard.
    np.savez(
        cache_dir / f"{min_key}.core.npz",
        cache_key=np.asarray(min_key),
        step_counts=np.asarray([6], dtype=np.int64),
        sustain_to_next=np.zeros((6, motif.SUSTAIN_TO_NEXT_DIM), dtype=np.float32),
    )
    # Invalid pooled file -> rejected; ch1 already has pooled/sustain_to_next -> skipped.
    (cache_dir / f"{min_key}.pooled.npy").write_bytes(b"corrupt")
    ch1_pre = _make_simple_chart("b/s1", p1, n_steps=6, time_lo=0.05, time_hi=0.25)
    ch1_pre._sustain_to_next_cache = (
        2,
        np.zeros((6, motif.SUSTAIN_TO_NEXT_DIM), dtype=np.float32),
    )
    ch1_pre._ddcl_mert_pooled_cache = (2, np.zeros((6, 2, 8), dtype=np.float16))
    assert not aux_shard_reuse.plan_shard_reuse(
        cache_dir, "t", [ch1_pre, ch2], ds_minimal, motif_k=2, need_pooled=True
    ).matches
    # Valid pooled header, ch1 already populated, ch2 still needs pooled -> k_prefix=1 gives 0 pairs.
    np.save(cache_dir / f"{min_key}.pooled.npy", np.zeros((6, 2, 8), dtype=np.float16))
    assert not aux_shard_reuse.plan_shard_reuse(
        cache_dir, "t", [ch1_pre, ch2], ds_minimal, motif_k=2, need_pooled=True
    ).matches
    # Missing sustain_to_next=False? Verify sustain_to_next IS matched when missing.
    plan_min = aux_shard_reuse.plan_shard_reuse(
        cache_dir, "t", [ch1, ch2], ds_minimal, motif_k=2, need_pooled=True
    )
    assert plan_min.matches
    assert "sustain_to_next" in plan_min.matches[0].mappings
    assert "mert_accent" not in plan_min.matches[0].mappings
    assert "motif" not in plan_min.matches[0].mappings

    # apply_shard_reuse: pooled_writer=None, _mmap=None, and stream shape mismatch.
    good_p = cache_dir / "ok.pooled.npy"
    np.save(good_p, np.ones((6, 2, 8), dtype=np.float16))
    sm_p = aux_shard_reuse.ShardMatch(
        core_path=cache_dir / "none.core.npz",
        pooled_path=good_p,
        mode="indexed",
        src_step_counts=np.asarray([6], dtype=np.int64),
        mappings={"pooled": [(0, 0)]},
        use_pooled=True,
    )
    ch_none_w = _make_simple_chart("b/s1", p1, n_steps=6, time_lo=0.05, time_hi=0.25)
    rep_none_w = aux_shard_reuse.apply_shard_reuse(
        aux_shard_reuse.ReusePlan(matches=[sm_p], protected_paths=()),
        [ch_none_w],
        ds_minimal,
        motif_k=2,
        pooled_writer=None,
    )
    assert rep_none_w.counts["pooled"] == 1
    assert ch_none_w._ddcl_mert_pooled_cache is not None

    with mock.patch.object(
        aux_shard_reuse.np,
        "load",
        return_value=np.ones((6, 2, 8), dtype=np.float16),
        autospec=True,
    ):
        rep_nomm = aux_shard_reuse.apply_shard_reuse(
            aux_shard_reuse.ReusePlan(matches=[sm_p], protected_paths=()),
            [_make_simple_chart("b/s1", p1, n_steps=6, time_lo=0.05, time_hi=0.25)],
            ds_minimal,
            motif_k=2,
        )
    assert rep_nomm.counts["pooled"] == 1

    # Stream shape mismatch does NOT increment counts["pooled"].
    ch_a = _make_simple_chart("b/s1", p1, n_steps=6, time_lo=0.05, time_hi=0.25)
    ch_b = _make_simple_chart("b/s2", p2, n_steps=4, time_lo=0.05, time_hi=0.25)
    bad_p = cache_dir / "mismatch.pooled.npy"
    np.save(bad_p, np.ones((10, 2, 8), dtype=np.float16))
    sm_mm = aux_shard_reuse.ShardMatch(
        core_path=cache_dir / "none.core.npz",
        pooled_path=bad_p,
        mode="indexed",
        src_step_counts=np.asarray([6, 4], dtype=np.int64),
        mappings={"pooled": [(0, 0), (1, 1)]},
        use_pooled=True,
    )
    with aux_pooled_stream.StreamingPooledWriter(
        cache_dir, "mm_w", [ch_a, ch_b], ds_minimal, force_mmap_pooled=True
    ) as writer:
        writer.write_chart(0, np.zeros((6, 2, 8), dtype=np.float16))
        # Pass wrong tail_shape/row_count by pairing source idx 0 (6 rows) -> target idx 1 (4 rows).
        sm_bad = dataclasses.replace(sm_mm, mappings={"pooled": [(0, 1)]})
        rep_mm = aux_shard_reuse.apply_shard_reuse(
            aux_shard_reuse.ReusePlan(matches=[sm_bad], protected_paths=()),
            [ch_a, ch_b],
            ds_minimal,
            motif_k=2,
            pooled_writer=writer,
        )
    assert rep_mm.counts["pooled"] == 0

    # Unsupported reuse family raises ValueError.
    with pytest.raises(ValueError, match="Unsupported aux reuse family"):
        aux_disk_cache_core.build_chart_reuse_keys([ch1], ds_cfg, family="bogus")

    # _sample_file_digest on empty and missing paths.
    assert aux_disk_cache_core._sample_file_digest("") == ("", None, "")
    assert aux_disk_cache_core._sample_file_digest(str(tmp_path / "nope.bin")) == (
        "nope.bin",
        None,
        "",
    )


def test_legacy_prefix_chroma_and_motif_k1_and_poisoned_drum_rejected(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(31)
    root = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    mert = rng.standard_normal((220, 8)).astype(np.float16)
    stems = np.abs(rng.standard_normal((24, 48, 36))).astype(np.float32) + 0.1
    chroma = rng.uniform(0.0, 1.0, (12, 240)).astype(np.float32)
    for b, s in (("b1", "s1"), ("b2", "s2")):
        d = root / b / s
        d.mkdir(parents=True)
        (d / f"{s}.ogg").write_bytes(b"fake-audio-bytes")
        np.save(d / f"{s}.muq.npy", mert)
        np.save(d / f"{s}.stems48_44k.npy", stems)
        np.save(d / f"{s}.chroma.npy", chroma)
    p1 = root / "b1" / "s1" / "s1.ogg"
    p2 = root / "b2" / "s2" / "s2.ogg"

    legacy_cfg = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=2,
        audio_cache_dtype="float16",
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=True,
        use_chroma_contour_sim_input=False,
        use_motif_input=True,
        motif_version=3,
        motif_top_k=1,
        mirror_augment=False,
    )
    target_cfg = dataclasses.replace(legacy_cfg, use_chroma_contour_sim_input=True)

    def _ch(sk: str, p: pathlib.Path) -> chart_mod.SelectionChart:
        c = _make_simple_chart(sk, p, n_steps=24, time_lo=0.2, time_hi=6.0)
        c._song_audio_loader = lambda: mert
        return c

    ch1 = _ch("b1/s1", p1)
    with mock.patch.dict(os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: "0"}):
        aux_features.precompute_selection_aux(
            [ch1],
            legacy_cfg,
            include_ddcl_mert_pooled=True,
            motif_v3_top_k=1,
            num_workers=1,
        )
    ch1._drum_local_sim_cache = np.zeros_like(ch1._drum_local_sim_cache)  # type: ignore[arg-type]
    lk = aux_disk_cache.build_cache_key([ch1], legacy_cfg, motif_k=1)
    assert lk is not None
    assert (
        ch1._mert_accent_cache is not None
        and ch1._sustain_to_next_cache is not None
        and ch1._local_audio_sim_cache is not None
        and ch1._drum_local_sim_cache is not None
        and ch1._motif_index_cache is not None
        and ch1._ddcl_mert_pooled_cache is not None
    )
    np.savez(
        cache_dir / f"{lk}.core.npz",
        cache_key=np.asarray(lk),
        radius=np.asarray(2, dtype=np.int64),
        step_counts=np.asarray([24], dtype=np.int64),
        mert_accent=ch1._mert_accent_cache[1],
        sustain_to_next=ch1._sustain_to_next_cache[1],
        local_audio_sim=ch1._local_audio_sim_cache[1],
        drum_local_sim=ch1._drum_local_sim_cache,
        motif_match_idx=ch1._motif_index_cache[1].match_idx,
        motif_match_sim=ch1._motif_index_cache[1].match_sim,
        motif_match_beat_lag=ch1._motif_index_cache[1].match_beat_lag,
    )
    np.save(cache_dir / f"{lk}.pooled.npy", ch1._ddcl_mert_pooled_cache[1])

    target_charts = [_ch("b1/s1", p1), _ch("b2/s2", p2)]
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
            target_charts,
            target_cfg,
            include_ddcl_mert_pooled=True,
            motif_v3_top_k=1,
            num_workers=1,
        )
    assert target_charts[0]._drum_local_sim_cache is not None
    assert np.any(target_charts[0]._drum_local_sim_cache)
    assert target_charts[0]._motif_index_cache is not None
    assert target_charts[0]._motif_index_cache[1].cand_idx is None


def test_inram_local_sim_derivation_and_streaming_has_chart(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(23)
    root = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    song_dir = root / "b" / "s1"
    song_dir.mkdir(parents=True)
    p1 = song_dir / "s1.ogg"
    p1.write_bytes(b"fake-audio-bytes")
    mert = rng.standard_normal((200, 8)).astype(np.float16)
    np.save(song_dir / "s1.muq.npy", mert)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_file_suffix=".muq.npy",
        audio_radius=2,
        audio_cache_dtype="float16",
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_local_audio_sim_input=True,
        mirror_augment=False,
    )
    ch1 = _make_simple_chart("b/s1", p1, n_steps=12, time_lo=0.2, time_hi=1.6)
    ch1._song_audio_loader = lambda: mert
    empty_plan = aux_shard_reuse.ReusePlan(matches=[], protected_paths=())
    rep = aux_shard_reuse.apply_shard_reuse(empty_plan, [ch1], ds_cfg, motif_k=0)
    assert not rep.reused_any and rep.shards_used == 0
    with mock.patch.dict(os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: "0"}):
        aux_features.precompute_selection_aux(
            [ch1], ds_cfg, include_ddcl_mert_pooled=True, num_workers=1
        )
    assert not aux_shard_reuse.plan_shard_reuse(
        cache_dir, "tk", [ch1], ds_cfg, motif_k=0, need_pooled=True
    ).matches
    ch_ram = _make_simple_chart("b/s1", p1, n_steps=12, time_lo=0.2, time_hi=1.6)
    ch_ram._ddcl_mert_pooled_cache = ch1._ddcl_mert_pooled_cache
    ch_ram._mert_accent_cache = ch1._mert_accent_cache
    ch_ram._sustain_to_next_cache = ch1._sustain_to_next_cache
    ch_ram._song_audio_loader = lambda: (_ for _ in ()).throw(
        AssertionError("should not load audio for in-bounds local_sim")
    )
    with mock.patch.dict(os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: "0"}):
        aux_features.precompute_selection_aux(
            [ch_ram], ds_cfg, include_ddcl_mert_pooled=True, num_workers=1
        )
    assert ch_ram._local_audio_sim_cache is not None
    assert ch1._local_audio_sim_cache is not None
    np.testing.assert_allclose(
        ch_ram._local_audio_sim_cache[1], ch1._local_audio_sim_cache[1], atol=1e-3
    )
    bad_zip = cache_dir / "bad.core.npz"
    bad_zip.write_bytes(b"not-a-zip")
    with aux_pooled_stream.StreamingPooledWriter(
        cache_dir,
        "sw_test",
        [ch1],
        ds_cfg,
        force_mmap_pooled=True,
        protected_filenames=(bad_zip,),
    ) as writer:
        assert not writer.has_chart(0)
        writer.write_chart(0, np.zeros((12, 2, 8), dtype=np.float16))
        assert writer.has_chart(0)
