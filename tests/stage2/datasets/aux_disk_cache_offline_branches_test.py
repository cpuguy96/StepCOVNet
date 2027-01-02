from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import zipfile
from typing import Any, cast

import numpy as np
import pytest

from stepcovnet.stage2 import config, constants, trainers
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_features,
)
from tests.stage2.datasets import aux_disk_cache_offline_test as helpers


def _write_npz(path: pathlib.Path, **arrays: object) -> pathlib.Path:
    cast(Any, np.savez)(path, **{k: np.asarray(v) for k, v in arrays.items()})
    return path


def _valid_spec(
    cfg: config.SelectionDatasetConfig, *, motif_k: int = 1
) -> dict[str, object]:
    return aux_disk_cache._core.build_feature_spec_payload(cfg, motif_k=motif_k)


def test_sidecar_helpers_skip_empty_duplicate_and_disallowed(
    tmp_path: pathlib.Path,
) -> None:
    audio_p = helpers._write_assets(tmp_path, "s1", write_chroma=False)
    (audio_p.with_name("s1.muq.npy")).unlink()
    cfg = helpers._cfg(tmp_path)
    c_empty = helpers._make_chart("bundle/e", "hard", tmp_path / "none.ogg", 4)
    c_empty.audio_path = ""
    c_dup1 = helpers._make_chart("bundle/s1", "easy", audio_p, 4)
    c_dup2 = helpers._make_chart("bundle/s1", "hard", audio_p, 4)
    assert (
        aux_disk_cache.has_primary_ssl_sidecar_on_disk([c_empty, c_dup1, c_dup2], cfg)
        is False
    )

    c_dis = helpers._make_chart("bundle/s1", "hard", audio_p, 4)
    c_dis.disallow_sibling_chroma = True
    assert (
        aux_disk_cache.has_chroma_sidecar_on_disk([c_dis, c_empty, c_dup1, c_dup2])
        is False
    )
    c_mem = helpers._make_chart("bundle/s1", "hard", audio_p, 4)
    c_mem.chroma = np.zeros((12, 8), dtype=np.float32)
    assert aux_disk_cache.has_chroma_sidecar_on_disk([c_mem]) is True


def test_offline_header_rejects_all_malformed_variants(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    audio_p = tmp_path / "bundle" / "s1" / "s1.ogg"
    cfg = helpers._cfg(tmp_path, use_motif=False)
    ch = helpers._make_chart("bundle/s1", "hard", audio_p, 6, seed=1)
    spec = _valid_spec(cfg, motif_k=1)

    # Empty charts / missing dir / hidden file / no-op config
    assert not aux_disk_cache.try_load_offline_cached_aux(
        tmp_path / "missing_dir", [ch], cfg, motif_k=1, need_pooled=False
    ).core_hit
    assert not aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [], cfg, motif_k=1, need_pooled=False
    ).core_hit
    noop_cfg = dataclasses.replace(
        cfg,
        use_mert_accent_input=False,
        use_sustain_to_next_input=False,
        use_local_audio_sim_input=False,
        use_drum_local_sim_input=False,
        use_chroma_contour_sim_input=False,
        use_motif_input=False,
    )
    assert aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch], noop_cfg, motif_k=1, need_pooled=False
    ).core_hit

    # Hidden file and corrupt zip
    (cache_dir / ".hidden.core.npz").write_bytes(b"ignore-me")
    (cache_dir / "bad00_zip.core.npz").write_bytes(b"not-a-zip")

    # Missing metadata member
    _write_npz(cache_dir / "bad01_nometa.core.npz", radius=np.int64(2))
    # Bad step_counts dtype (float32 instead of integer)
    _write_npz(
        cache_dir / "bad02_sc_dtype.core.npz",
        radius=np.int64(2),
        step_counts=np.asarray([6.0], dtype=np.float32),
        aux_index_version=np.int64(1),
        feature_spec_json=json.dumps(spec),
    )
    # Wrong aux_index_version
    _write_npz(
        cache_dir / "bad03_ver.core.npz",
        radius=np.int64(2),
        step_counts=np.asarray([6], dtype=np.int64),
        aux_index_version=np.int64(99),
        feature_spec_json=json.dumps(spec),
    )
    # feature_spec_json size != 1
    _write_npz(
        cache_dir / "bad04_spec_size.core.npz",
        radius=np.int64(2),
        step_counts=np.asarray([6], dtype=np.int64),
        aux_index_version=np.int64(1),
        feature_spec_json=np.asarray(["{}", "{}"], dtype=object).astype("U2"),
    )
    # feature_spec_json not a dict
    _write_npz(
        cache_dir / "bad05_spec_list.core.npz",
        radius=np.int64(2),
        step_counts=np.asarray([6], dtype=np.int64),
        aux_index_version=np.int64(1),
        feature_spec_json=json.dumps([1, 2, 3]),
    )
    # feature_spec_json wrong version (bool)
    bad_spec = dict(spec, version=True)
    _write_npz(
        cache_dir / "bad06_spec_ver.core.npz",
        radius=np.int64(2),
        step_counts=np.asarray([6], dtype=np.int64),
        aux_index_version=np.int64(1),
        feature_spec_json=json.dumps(bad_spec),
    )

    # Valid metadata headers but missing required core array (and no pooled) -> line 273.
    _write_npz(
        cache_dir / "bad07_no_core_no_pooled.core.npz",
        radius=np.int64(2),
        step_counts=np.asarray([6], dtype=np.int64),
        aux_index_version=np.int64(1),
        feature_spec_json=json.dumps(spec),
    )

    res = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch], cfg, motif_k=1, need_pooled=False
    )
    assert not res.core_hit


def test_offline_motif_k1_bad_candidates_pooled_only_and_fallthrough(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    audio_p = helpers._write_assets(tmp_path, "s1")
    cfg_k1 = dataclasses.replace(
        helpers._cfg(tmp_path, use_motif=True, motif_k=1), motif_version=1
    )
    ch_src = helpers._make_chart("bundle/s1", "hard", audio_p, 8, seed=31)
    key = aux_disk_cache.build_cache_key([ch_src], cfg_k1, motif_k=1)
    assert key is not None
    aux_features.precompute_selection_aux(
        [ch_src], cfg_k1, include_ddcl_mert_pooled=True, num_workers=1
    )
    src_core = cache_dir / f"{key}.core.npz"
    src_pooled = cache_dir / f"{key}.pooled.npy"

    # Copy valid core+pooled as fallback candidate, and add bad-shape candidates
    # with newer mtime/verified hash so the loop skips them before succeeding.
    with np.load(src_core, allow_pickle=False) as npz:
        base_data = {k: npz[k] for k in npz.files}

    bad_scalar = cache_dir / "z_bad_scalar.core.npz"
    np.savez(
        bad_scalar,
        **{**base_data, "mert_accent": np.zeros((3, 1), dtype=np.float32)},
    )
    bad_motif = cache_dir / "y_bad_motif.core.npz"
    np.savez(
        bad_motif,
        **{**base_data, "motif_match_idx": np.zeros((3,), dtype=np.int64)},
    )
    bad_corrupt = cache_dir / "x_bad_corrupt.core.npz"
    with (
        zipfile.ZipFile(src_core, "r") as zin,
        zipfile.ZipFile(bad_corrupt, "w") as zout,
    ):
        for info in zin.infolist():
            if info.filename == "mert_accent.npy":
                zout.writestr(info, b"corrupt-npy-bytes")
            else:
                zout.writestr(info, zin.read(info.filename))

    # Create a second pooled file so load_pooled_fn returning False on first falls through.
    alt_core = cache_dir / "a_alt_pooled.core.npz"
    alt_core.write_bytes(src_core.read_bytes())
    alt_pooled = cache_dir / "a_alt_pooled.pooled.npy"
    alt_pooled.write_bytes(src_pooled.read_bytes())
    # Give bad candidates newer mtime so they are tried and skipped before alt_core succeeds.
    future_t = float(alt_core.stat().st_mtime) + 100.0
    for idx_off, p in enumerate((bad_scalar, bad_motif, bad_corrupt)):
        os.utime(p, (future_t + idx_off, future_t + idx_off))

    audio_p.unlink()
    audio_p.with_name("s1.muq.npy").unlink()

    ch_k1 = helpers._make_chart("bundle/s1", "hard", audio_p, 8, seed=31)
    calls = 0

    def _fail_first_pooled(path: pathlib.Path, *args: object, **kwargs: object) -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            return False
        return aux_disk_cache._load_pooled_bundle(path, *args, **kwargs)  # type: ignore[arg-type]

    res = aux_disk_cache._offline.try_load_offline_cached_aux(
        cache_dir,
        [ch_k1],
        cfg_k1,
        motif_k=1,
        need_pooled=True,
        load_pooled_fn=_fail_first_pooled,
    )
    assert res.core_hit and res.pooled_hit and res.timeline_verified
    assert calls == 2
    assert ch_k1._motif_index_cache is not None

    # Core-only offline hit (need_pooled=False) covers skip-pooled branch.
    ch_co = helpers._make_chart("bundle/s1", "hard", audio_p, 8, seed=31)
    res_co = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_co], cfg_k1, motif_k=1, need_pooled=False
    )
    assert res_co.core_hit and res_co.pooled_hit
    assert ch_co._ddcl_mert_pooled_cache is None

    # Pooled-only offline hit (need_core_arrays=False, need_pooled=True)
    pooled_only_cfg = dataclasses.replace(
        cfg_k1,
        use_mert_accent_input=False,
        use_sustain_to_next_input=False,
        use_local_audio_sim_input=False,
        use_drum_local_sim_input=False,
        use_chroma_contour_sim_input=False,
        use_motif_input=False,
    )
    ch_po = helpers._make_chart("bundle/s1", "hard", audio_p, 8, seed=31)
    res_po = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_po], pooled_only_cfg, motif_k=1, need_pooled=True
    )
    assert res_po.core_hit and res_po.pooled_hit
    assert ch_po._ddcl_mert_pooled_cache is not None


def test_aux_features_offline_chroma_miss_and_same_song_chroma_reuse(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    # 1) Offline derive_chroma when NO matching base cache exists -> falls through cleanly.
    audio_p = helpers._write_assets(tmp_path, "s1", write_chroma=True)
    chroma_cfg = helpers._cfg(tmp_path, use_chroma_sim=True, use_motif=False)
    orig_muq = audio_p.with_name("s1.muq.npy")
    saved_muq = orig_muq.read_bytes()
    orig_muq.unlink()
    ch_miss = helpers._make_chart("bundle/s1", "hard", audio_p, 8, seed=41)
    with pytest.raises(FileNotFoundError):
        aux_features.precompute_selection_aux(
            [ch_miss], chroma_cfg, include_ddcl_mert_pooled=False, num_workers=1
        )

    # 2) Two difficulties of the same song reuse grp_chroma[ckey] inside _warm_song_group.
    orig_muq.write_bytes(saved_muq)
    c1 = helpers._make_chart("bundle/s1", "easy", audio_p, 8, seed=41)
    c2 = helpers._make_chart("bundle/s1", "hard", audio_p, 8, seed=42)
    aux_features.precompute_selection_aux(
        [c1, c2], chroma_cfg, include_ddcl_mert_pooled=False, num_workers=1
    )
    assert c1._chroma_contour_sim_cache is not None
    assert c2._chroma_contour_sim_cache is not None


def test_report_precompute_aux_only_disabled_empty_and_uncacheable(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio_p = tmp_path / "missing.ogg"
    ch = helpers._make_chart("bundle/s1", "hard", audio_p, 6, seed=5)
    ds_cfg = helpers._cfg(tmp_path, use_motif=False)

    # cache_dir disabled + empty val_charts
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, "0")
    s_dis = trainers._report_precompute_aux_only(
        [ch], [], ds_cfg, include_motif_v3=False, motif_v3_k=1
    )
    assert s_dis["cache_dir"] is None
    assert s_dis["train"]["cache_key"] is None
    assert "status=disabled" in capsys.readouterr().out

    # cache_dir enabled, s_key is None (offline / uncacheable)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))
    s_off = trainers._report_precompute_aux_only(
        [ch], [], ds_cfg, include_motif_v3=False, motif_v3_k=1
    )
    assert s_off["train"]["cache_key"] is None
    assert "status=offline_or_uncacheable" in capsys.readouterr().out
    assert ds_cfg.audio_feature_type == constants.AUDIO_TYPE_MERT
