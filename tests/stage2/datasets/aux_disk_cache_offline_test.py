from __future__ import annotations

import dataclasses
import pathlib
import zipfile

import numpy as np
import pytest

from stepcovnet.stage2 import config, constants, motif, train
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_disk_cache_core,
    aux_features,
)
from stepcovnet.stage2.datasets import chart as chart_mod
from tests.stage2 import _fixtures


def _make_chart(
    song_key: str,
    difficulty: str,
    audio_path: pathlib.Path,
    n_steps: int,
    *,
    bpm: float = 140.0,
    seed: int = 0,
    time_shift: float = 0.0,
    mert_suffix: str = ".muq.npy",
) -> chart_mod.SelectionChart:
    rng = np.random.default_rng(seed)
    times = np.sort(
        rng.uniform(0.2 + time_shift, 1.6 + time_shift, size=n_steps)
    ).astype(np.float64)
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
        npy_p = audio_path.with_name(f"{audio_path.stem}{mert_suffix}")
        return np.load(npy_p)

    ch._song_audio_loader = _loader
    return ch


def _write_assets(
    root: pathlib.Path,
    song_id: str,
    *,
    suffix: str = ".muq.npy",
    n_frames: int = 240,
    dim: int = 8,
    seed: int = 1,
    write_stems: bool = False,
    write_chroma: bool = False,
) -> pathlib.Path:
    song_dir = root / "bundle" / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    audio_path = song_dir / f"{song_id}.ogg"
    audio_path.write_bytes(b"fake-audio-bytes")
    rng = np.random.default_rng(seed)
    mert = rng.normal(size=(n_frames, dim)).astype(np.float32)
    np.save(song_dir / f"{song_id}{suffix}", mert)
    if write_stems:
        stems = rng.normal(size=(4, 48, 441)).astype(np.float32)
        np.save(song_dir / f"{song_id}.stems48_44k.npy", stems)
    if write_chroma:
        chroma = rng.uniform(0.0, 1.0, size=(12, 320)).astype(np.float32)
        np.save(song_dir / f"{song_id}.chroma.npy", chroma)
    return audio_path


def _cfg(
    root: pathlib.Path,
    *,
    suffix: str = ".muq.npy",
    radius: int = 2,
    use_accent: bool = True,
    use_s2n: bool = False,
    use_local_sim: bool = False,
    use_drum_sim: bool = False,
    use_chroma_sim: bool = False,
    use_motif: bool = True,
    motif_k: int = 2,
    motif_min_sim: float = 0.5,
) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path=str(root / "idx.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir="",
        mert_file_suffix=suffix,
        audio_radius=radius,
        audio_cache_dtype="float16",
        use_mert_accent_input=use_accent,
        use_sustain_to_next_input=use_s2n,
        use_local_audio_sim_input=use_local_sim,
        use_drum_local_sim_input=use_drum_sim,
        use_chroma_contour_sim_input=use_chroma_sim,
        use_motif_input=use_motif,
        motif_version=3 if use_motif else 1,
        motif_top_k=motif_k,
        motif_min_sim=motif_min_sim,
        mirror_augment=False,
    )


def _strip_timeline_hash(core_path: pathlib.Path, out_path: pathlib.Path) -> None:
    """Copy a ``.core.npz`` removing ``chart_timeline_hash.npy`` (legacy tarball)."""
    with (
        zipfile.ZipFile(core_path, "r") as src,
        zipfile.ZipFile(out_path, "w") as dst,
    ):
        for info in src.infolist():
            if info.filename == "chart_timeline_hash.npy":
                continue
            dst.writestr(info, src.read(info.filename))


def _rewrite_core_array(core_path: pathlib.Path, member: str, arr: np.ndarray) -> None:
    """Overwrite a single ``.npy`` entry inside ``core_path``."""
    tmp = core_path.with_suffix(".tmp.npz")
    with np.load(core_path, allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}
    data[member] = arr
    np.savez(tmp, **data)
    tmp.replace(core_path)


def test_compute_chart_timeline_hash_is_portable_and_sensitive(
    tmp_path: pathlib.Path,
) -> None:
    c1 = _make_chart("bundle/s1", "hard", tmp_path / "machine_a" / "s1.ogg", 10, seed=1)
    c2 = _make_chart("bundle/s1", "hard", tmp_path / "machine_b" / "s1.ogg", 10, seed=1)
    c_bpm = _make_chart("bundle/s1", "hard", tmp_path / "s1.ogg", 10, bpm=141.0, seed=1)
    c_shift = _make_chart(
        "bundle/s1", "hard", tmp_path / "s1.ogg", 10, seed=1, time_shift=0.05
    )

    h1 = aux_disk_cache.compute_chart_timeline_hash([c1])
    assert h1 == aux_disk_cache.compute_chart_timeline_hash([c2])
    assert h1 != aux_disk_cache.compute_chart_timeline_hash([c_bpm])
    assert h1 != aux_disk_cache.compute_chart_timeline_hash([c_shift])
    assert h1 != aux_disk_cache.compute_chart_timeline_hash([c1, c2])


def test_has_primary_ssl_sidecar_on_disk(tmp_path: pathlib.Path) -> None:
    audio_p = _write_assets(tmp_path, "s1", write_chroma=True)
    cfg = _cfg(tmp_path)
    ch = _make_chart("bundle/s1", "hard", audio_p, 8)
    assert aux_disk_cache.has_primary_ssl_sidecar_on_disk([ch], cfg) is True

    (audio_p.with_name("s1.muq.npy")).unlink()
    assert aux_disk_cache.has_primary_ssl_sidecar_on_disk([ch], cfg) is False
    # Even though .chroma.npy is still on disk, primary SSL sidecar is absent.
    assert aux_disk_cache.has_chroma_sidecar_on_disk([ch]) is True

    non_mert_cfg = dataclasses.replace(cfg, audio_feature_type="none")
    assert aux_disk_cache.has_primary_ssl_sidecar_on_disk([ch], non_mert_cfg) is False


def test_offline_cache_hit_and_manifest_rejections(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    audio_p = _write_assets(tmp_path, "s1", suffix=".muq.npy")
    cfg = _cfg(tmp_path, suffix=".muq.npy", radius=2, motif_k=2, motif_min_sim=0.5)
    ch_src = _make_chart("bundle/s1", "hard", audio_p, 12, seed=42)
    aux_features.precompute_selection_aux(
        [ch_src], cfg, include_ddcl_mert_pooled=True, num_workers=1
    )
    assert ch_src._mert_accent_cache is not None
    assert ch_src._ddcl_mert_pooled_cache is not None
    ref_accent = ch_src._mert_accent_cache[1].copy()
    ref_pooled = np.array(ch_src._ddcl_mert_pooled_cache[1], copy=True)

    # Simulate Colab '*__meta' unpack: delete raw audio and raw SSL sidecar.
    audio_p.unlink()
    audio_p.with_name("s1.muq.npy").unlink()

    # 1) Verified chart_timeline_hash HIT via precompute_selection_aux.
    ch_off = _make_chart("bundle/s1", "hard", audio_p, 12, seed=42)
    assert aux_disk_cache.build_cache_key([ch_off], cfg, motif_k=2) is None
    aux_features.precompute_selection_aux(
        [ch_off], cfg, include_ddcl_mert_pooled=True, num_workers=1
    )
    out = capsys.readouterr().out
    assert "[selection_aux] offline cache HIT (" in out
    assert "timeline_verified=True" in out
    assert ch_off._mert_accent_cache is not None
    assert ch_off._ddcl_mert_pooled_cache is not None
    np.testing.assert_allclose(ch_off._mert_accent_cache[1], ref_accent)
    np.testing.assert_allclose(ch_off._ddcl_mert_pooled_cache[1], ref_pooled)

    # 2) chart_timeline_hash mismatch -> HARD REJECT.
    ch_bad_tl = _make_chart("bundle/s1", "hard", audio_p, 12, seed=42, time_shift=0.1)
    res_tl = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_bad_tl], cfg, motif_k=2, need_pooled=True
    )
    assert not res_tl.core_hit and not res_tl.pooled_hit

    # 3) Wrong mert_file_suffix (.omar_rq.npy vs .muq.npy) -> REJECT.
    cfg_omar = dataclasses.replace(cfg, mert_file_suffix=".omar_rq.npy")
    ch_omar = _make_chart("bundle/s1", "hard", audio_p, 12, seed=42)
    res_omar = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_omar], cfg_omar, motif_k=2, need_pooled=True
    )
    assert not res_omar.core_hit and not res_omar.pooled_hit

    # 4) Wrong audio_radius -> REJECT.
    cfg_r5 = dataclasses.replace(cfg, audio_radius=5)
    ch_r5 = _make_chart("bundle/s1", "hard", audio_p, 12, seed=42)
    res_r5 = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_r5], cfg_r5, motif_k=2, need_pooled=True
    )
    assert not res_r5.core_hit and not res_r5.pooled_hit

    # 5) Wrong motif spec -> REJECT.
    cfg_motif = dataclasses.replace(cfg, motif_min_sim=0.9)
    ch_motif = _make_chart("bundle/s1", "hard", audio_p, 12, seed=42)
    res_motif = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_motif], cfg_motif, motif_k=2, need_pooled=True
    )
    assert not res_motif.core_hit and not res_motif.pooled_hit

    # 6) Wrong step_counts -> REJECT.
    ch_steps = _make_chart("bundle/s1", "hard", audio_p, 10, seed=42)
    res_steps = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_steps], cfg, motif_k=2, need_pooled=True
    )
    assert not res_steps.core_hit and not res_steps.pooled_hit

    # 7) Wrong secondary_mert_file_suffix / ddcl_audio_steps -> REJECT.
    for bad_cfg in (
        dataclasses.replace(cfg, secondary_mert_file_suffix=".omar_rq.npy"),
        dataclasses.replace(cfg, ddcl_audio_steps=cfg.ddcl_audio_steps + 1),
    ):
        ch_bad = _make_chart("bundle/s1", "hard", audio_p, 12, seed=42)
        res_bad = aux_disk_cache.try_load_offline_cached_aux(
            cache_dir, [ch_bad], bad_cfg, motif_k=2, need_pooled=True
        )
        assert not res_bad.core_hit and not res_bad.pooled_hit


def test_offline_poisoned_zero_sidecar_unlinks_only_matched_cache(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    audio_p = _write_assets(tmp_path, "s1", write_stems=True)
    cfg = _cfg(tmp_path, use_drum_sim=True, use_motif=False)
    ch = _make_chart("bundle/s1", "hard", audio_p, 10, seed=7)
    key = aux_disk_cache.build_cache_key([ch], cfg, motif_k=1)
    assert key is not None
    aux_features.precompute_selection_aux(
        [ch], cfg, include_ddcl_mert_pooled=False, num_workers=1
    )
    matched_core = cache_dir / f"{key}.core.npz"
    assert matched_core.is_file()

    # Poison matched core with all-zero drum_local_sim.
    _rewrite_core_array(
        matched_core,
        "drum_local_sim",
        np.zeros((10, motif.DRUM_LOCAL_SIM_DIM), dtype=np.float32),
    )

    # Also plant a FOREIGN unmatched all-zero .core.npz (different radius).
    foreign_core = cache_dir / "deadbeef_foreign.core.npz"
    with np.load(matched_core, allow_pickle=False) as npz:
        foreign_data = {k: npz[k] for k in npz.files}
    foreign_data["radius"] = np.asarray(99, dtype=np.int64)
    np.savez(foreign_core, **foreign_data)

    audio_p.unlink()
    audio_p.with_name("s1.muq.npy").unlink()
    audio_p.with_name("s1.stems48_44k.npy").unlink()

    ch_off = _make_chart("bundle/s1", "hard", audio_p, 10, seed=7)
    res = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_off], cfg, motif_k=1, need_pooled=False
    )
    assert not res.core_hit
    assert not matched_core.exists()
    assert foreign_core.exists()


def test_offline_legacy_core_without_hash_pairs_with_separate_base_pooled(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    audio_p = _write_assets(tmp_path, "s1", write_stems=True)
    base_cfg = _cfg(tmp_path, use_drum_sim=False, use_motif=False)
    drum_cfg = _cfg(tmp_path, use_drum_sim=True, use_motif=False)

    ch_base = _make_chart("bundle/s1", "hard", audio_p, 10, seed=9)
    base_key = aux_disk_cache.build_cache_key([ch_base], base_cfg, motif_k=1)
    assert base_key is not None
    aux_features.precompute_selection_aux(
        [ch_base], base_cfg, include_ddcl_mert_pooled=True, num_workers=1
    )
    assert ch_base._ddcl_mert_pooled_cache is not None
    ref_pooled = np.array(ch_base._ddcl_mert_pooled_cache[1], copy=True)

    ch_drum = _make_chart("bundle/s1", "hard", audio_p, 10, seed=9)
    drum_key = aux_disk_cache.build_cache_key([ch_drum], drum_cfg, motif_k=1)
    assert drum_key is not None
    aux_features.precompute_selection_aux(
        [ch_drum], drum_cfg, include_ddcl_mert_pooled=False, num_workers=1
    )
    assert ch_drum._drum_local_sim_cache is not None
    ref_drum = ch_drum._drum_local_sim_cache.copy()

    # Convert both cores to legacy (strip chart_timeline_hash.npy).
    # Note: drum core has NO .pooled.npy; base core DOES have base_key.pooled.npy.
    legacy_base = cache_dir / "legacy_base00.core.npz"
    legacy_drum = cache_dir / "legacy_drum00.core.npz"
    _strip_timeline_hash(cache_dir / f"{base_key}.core.npz", legacy_base)
    _strip_timeline_hash(cache_dir / f"{drum_key}.core.npz", legacy_drum)
    (cache_dir / f"{base_key}.pooled.npy").rename(
        cache_dir / "legacy_base00.pooled.npy"
    )
    (cache_dir / f"{base_key}.core.npz").unlink()
    (cache_dir / f"{drum_key}.core.npz").unlink()

    # Remove raw audio/sidecars for offline run.
    audio_p.unlink()
    audio_p.with_name("s1.muq.npy").unlink()
    audio_p.with_name("s1.stems48_44k.npy").unlink()

    ch_off = _make_chart("bundle/s1", "hard", audio_p, 10, seed=9)
    aux_features.precompute_selection_aux(
        [ch_off], drum_cfg, include_ddcl_mert_pooled=True, num_workers=1
    )
    out = capsys.readouterr().out
    assert "offline cache HIT (core=legacy_drum0, pooled=legacy_base0" in out
    assert "timeline_verified=False" in out
    assert ch_off._drum_local_sim_cache is not None
    assert ch_off._ddcl_mert_pooled_cache is not None
    np.testing.assert_allclose(ch_off._drum_local_sim_cache, ref_drum)
    np.testing.assert_allclose(ch_off._ddcl_mert_pooled_cache[1], ref_pooled)

    # Now add a timeline-verified drum core paired with legacy hashless base .pooled.npy.
    # Because the pooled file lacks chart_timeline_hash, combined timeline_verified is False.
    verified_drum = cache_dir / "verif_drum000.core.npz"
    verified_data = {
        **dict(np.load(legacy_drum, allow_pickle=False)),
        "chart_timeline_hash": np.asarray(
            aux_disk_cache_core.compute_chart_timeline_hash([ch_off])
        ),
    }
    np.savez(verified_drum, **verified_data)
    ch_pref = _make_chart("bundle/s1", "hard", audio_p, 10, seed=9)
    res_pref = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_pref], drum_cfg, motif_k=1, need_pooled=True
    )
    assert res_pref.core_hit and res_pref.pooled_hit
    assert res_pref.core_stem == "verif_drum000"
    assert res_pref.pooled_stem == "legacy_base00"
    assert res_pref.timeline_verified is False

    # Adding a timeline-verified base .core.npz + .pooled.npy flips timeline_verified to True.
    verified_base = cache_dir / "verif_base000.core.npz"
    v_base_data = {
        **dict(np.load(legacy_base, allow_pickle=False)),
        "chart_timeline_hash": np.asarray(
            aux_disk_cache_core.compute_chart_timeline_hash([ch_off])
        ),
    }
    np.savez(verified_base, **v_base_data)
    (cache_dir / "verif_base000.pooled.npy").write_bytes(
        (cache_dir / "legacy_base00.pooled.npy").read_bytes()
    )
    ch_pref2 = _make_chart("bundle/s1", "hard", audio_p, 10, seed=9)
    res_pref2 = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_pref2], drum_cfg, motif_k=1, need_pooled=True
    )
    assert res_pref2.core_hit and res_pref2.pooled_hit
    assert res_pref2.core_stem == "verif_drum000"
    assert res_pref2.pooled_stem == "verif_base000"
    assert res_pref2.timeline_verified is True


def test_offline_derive_chroma_on_top_of_base_cache(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    audio_p = _write_assets(tmp_path, "s1", write_chroma=True)
    base_cfg = _cfg(tmp_path, use_chroma_sim=False, use_motif=False)
    chroma_cfg = _cfg(tmp_path, use_chroma_sim=True, use_motif=False)

    ch_base = _make_chart("bundle/s1", "hard", audio_p, 10, seed=11)
    aux_features.precompute_selection_aux(
        [ch_base], base_cfg, include_ddcl_mert_pooled=True, num_workers=1
    )
    assert ch_base._ddcl_mert_pooled_cache is not None
    ref_pooled = np.array(ch_base._ddcl_mert_pooled_cache[1], copy=True)

    # Delete raw audio + SSL sidecar, KEEP raw .chroma.npy!
    audio_p.unlink()
    audio_p.with_name("s1.muq.npy").unlink()

    ch_off = _make_chart("bundle/s1", "hard", audio_p, 10, seed=11)
    assert aux_disk_cache.build_cache_key([ch_off], chroma_cfg, motif_k=1) is not None
    assert not aux_disk_cache.has_primary_ssl_sidecar_on_disk([ch_off], chroma_cfg)
    assert aux_disk_cache.has_chroma_sidecar_on_disk([ch_off])

    aux_features.precompute_selection_aux(
        [ch_off], chroma_cfg, include_ddcl_mert_pooled=True, num_workers=1
    )
    out = capsys.readouterr().out
    assert "[selection_aux] offline cache HIT (" in out
    assert ch_off._chroma_contour_sim_cache is not None
    assert np.any(ch_off._chroma_contour_sim_cache)
    assert ch_off._ddcl_mert_pooled_cache is not None
    np.testing.assert_allclose(ch_off._ddcl_mert_pooled_cache[1], ref_pooled)


def test_offline_skips_when_in_memory_stems_override_is_present(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    audio_p = _write_assets(tmp_path, "s1", write_stems=True)
    cfg = _cfg(tmp_path, use_drum_sim=True, use_motif=False)
    ch_src = _make_chart("bundle/s1", "hard", audio_p, 10, seed=3)
    aux_features.precompute_selection_aux(
        [ch_src], cfg, include_ddcl_mert_pooled=False, num_workers=1
    )

    audio_p.unlink()
    audio_p.with_name("s1.muq.npy").unlink()
    audio_p.with_name("s1.stems48_44k.npy").unlink()

    # Passing an in-memory stems override must NOT silently reuse cached drum_local_sim.
    ch_mem = _make_chart("bundle/s1", "hard", audio_p, 10, seed=3)
    ch_mem.stems48_44k = np.full((4, 48, 441), 0.25, dtype=np.float32)
    with pytest.raises(FileNotFoundError):
        aux_features.precompute_selection_aux(
            [ch_mem], cfg, include_ddcl_mert_pooled=False, num_workers=1
        )


@pytest.mark.parametrize("flag", ["--precompute_aux_only", "--precompute-aux-only"])
def test_precompute_aux_only_cli_builds_cache_and_exits_zero(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "model_out"
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    index_path = _fixtures._write_synthetic_selection_dataset(
        tmp_path, with_mel=False, with_mert=True, mert_dim=8
    )
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path=str(index_path),
            data_root=str(tmp_path),
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            mert_features_dir="",
            mert_file_suffix=".mert.npy",
            audio_radius=2,
            audio_cache_dtype="float16",
            use_mert_accent_input=True,
            use_motif_input=False,
            mirror_augment=False,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            use_mert_attack_sustain=False,
        ),
        run=config.SelectionRunConfig(
            epoch=1,
            steps_per_epoch=1,
            model_output_dir=str(out_dir),
        ),
    )
    cfg_path = tmp_path / "exp.json"
    exp.to_json(cfg_path)

    rc = train.main(["--config", str(cfg_path), flag])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[precompute_aux_only] split=train" in out
    assert "[precompute_aux_only] split=val" in out
    assert ".core.npz" in out
    assert ".pooled.npy" in out
    assert list(cache_dir.glob("*.core.npz"))
    assert list(cache_dir.glob("*.pooled.npy"))
    # Must NOT create training output directory or model checkpoints.
    assert not out_dir.exists()


def test_offline_legacy_poisoned_zero_sidecar_is_not_unlinked(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    audio_p = _write_assets(tmp_path, "s1", write_stems=True)
    cfg = _cfg(tmp_path, use_drum_sim=True, use_motif=False)
    ch = _make_chart("bundle/s1", "hard", audio_p, 10, seed=13)
    key = aux_disk_cache.build_cache_key([ch], cfg, motif_k=1)
    assert key is not None
    aux_features.precompute_selection_aux(
        [ch], cfg, include_ddcl_mert_pooled=False, num_workers=1
    )
    src_core = cache_dir / f"{key}.core.npz"
    legacy_core = cache_dir / "legacy_poisoned.core.npz"
    _strip_timeline_hash(src_core, legacy_core)
    _rewrite_core_array(
        legacy_core,
        "drum_local_sim",
        np.zeros((10, motif.DRUM_LOCAL_SIM_DIM), dtype=np.float32),
    )
    src_core.unlink()

    audio_p.unlink()
    audio_p.with_name("s1.muq.npy").unlink()
    audio_p.with_name("s1.stems48_44k.npy").unlink()

    ch_off = _make_chart("bundle/s1", "hard", audio_p, 10, seed=13)
    res = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_off], cfg, motif_k=1, need_pooled=False
    )
    assert not res.core_hit
    assert legacy_core.exists()
    assert ch_off._drum_local_sim_cache is None


def test_offline_derive_chroma_over_legacy_base_does_not_launder_hash(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    audio_p = _write_assets(tmp_path, "s1", write_chroma=True)
    base_cfg = _cfg(tmp_path, use_chroma_sim=False, use_motif=False)
    chroma_cfg = _cfg(tmp_path, use_chroma_sim=True, use_motif=False)

    ch_base = _make_chart("bundle/s1", "hard", audio_p, 10, seed=19)
    base_key = aux_disk_cache.build_cache_key([ch_base], base_cfg, motif_k=1)
    assert base_key is not None
    aux_features.precompute_selection_aux(
        [ch_base], base_cfg, include_ddcl_mert_pooled=True, num_workers=1
    )
    legacy_core = cache_dir / "legacy_chbase.core.npz"
    _strip_timeline_hash(cache_dir / f"{base_key}.core.npz", legacy_core)
    (cache_dir / f"{base_key}.pooled.npy").rename(
        cache_dir / "legacy_chbase.pooled.npy"
    )
    (cache_dir / f"{base_key}.core.npz").unlink()

    audio_p.unlink()
    audio_p.with_name("s1.muq.npy").unlink()

    ch_off = _make_chart("bundle/s1", "hard", audio_p, 10, seed=19)
    chroma_key = aux_disk_cache.build_cache_key([ch_off], chroma_cfg, motif_k=1)
    assert chroma_key is not None
    aux_features.precompute_selection_aux(
        [ch_off], chroma_cfg, include_ddcl_mert_pooled=True, num_workers=1
    )
    out = capsys.readouterr().out
    assert "skipped_save_unverified_base" in out
    assert "timeline_verified=False" in out
    assert ch_off._chroma_contour_sim_cache is not None
    assert not (cache_dir / f"{chroma_key}.core.npz").exists()


def test_offline_failed_pooled_leaves_chart_caches_unmutated(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

    audio_p = _write_assets(tmp_path, "s1")
    cfg = _cfg(tmp_path, use_motif=True, motif_k=2)
    ch_src = _make_chart("bundle/s1", "hard", audio_p, 10, seed=23)
    key = aux_disk_cache.build_cache_key([ch_src], cfg, motif_k=2)
    assert key is not None
    aux_features.precompute_selection_aux(
        [ch_src], cfg, include_ddcl_mert_pooled=True, num_workers=1
    )
    # Remove .pooled.npy (missing) -> must leave chart caches completely untouched.
    pooled_p = cache_dir / f"{key}.pooled.npy"
    pooled_p.unlink()

    audio_p.unlink()
    audio_p.with_name("s1.muq.npy").unlink()

    ch_miss = _make_chart("bundle/s1", "hard", audio_p, 10, seed=23)
    res_miss = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_miss], cfg, motif_k=2, need_pooled=True
    )
    assert not res_miss.core_hit and not res_miss.pooled_hit
    assert ch_miss._mert_accent_cache is None
    assert ch_miss._motif_index_cache is None
    assert ch_miss._ddcl_mert_pooled_cache is None

    # Corrupt .pooled.npy payload -> also leaves chart caches completely untouched.
    pooled_p.write_bytes(b"corrupt-not-npy")
    ch_bad = _make_chart("bundle/s1", "hard", audio_p, 10, seed=23)
    res_bad = aux_disk_cache.try_load_offline_cached_aux(
        cache_dir, [ch_bad], cfg, motif_k=2, need_pooled=True
    )
    assert not res_bad.core_hit and not res_bad.pooled_hit
    assert ch_bad._mert_accent_cache is None
    assert ch_bad._motif_index_cache is None
    assert ch_bad._ddcl_mert_pooled_cache is None


def test_has_primary_ssl_sidecar_extra_sources_and_mirror(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary_root = tmp_path / "primary"
    extra_root = tmp_path / "extra"
    mirror_root = tmp_path / "mirror"
    primary_root.mkdir()
    audio_extra = _write_assets(extra_root, "sx", suffix=".muq.npy")
    cfg = dataclasses.replace(
        _cfg(primary_root, suffix=".muq.npy"),
        extra_sources=(("extra", str(extra_root)),),
    )
    ch_extra = _make_chart("bundle/sx", "hard", audio_extra, 8)
    assert aux_disk_cache.has_primary_ssl_sidecar_on_disk([ch_extra], cfg) is True

    # Delete original sidecar and stage only under STEPCOVNET_MERT_MIRROR_DIR.
    orig_npy = audio_extra.with_name("sx.muq.npy")
    mirrored_npy = mirror_root / extra_root.name / "bundle" / "sx" / "sx.muq.npy"
    mirrored_npy.parent.mkdir(parents=True, exist_ok=True)
    mirrored_npy.write_bytes(orig_npy.read_bytes())
    orig_npy.unlink()
    assert aux_disk_cache.has_primary_ssl_sidecar_on_disk([ch_extra], cfg) is False

    monkeypatch.setenv("STEPCOVNET_MERT_MIRROR_DIR", str(mirror_root))
    assert aux_disk_cache.has_primary_ssl_sidecar_on_disk([ch_extra], cfg) is True
