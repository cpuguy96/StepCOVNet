from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest

from stepcovnet.stage2 import config, constants, motif, motif_audio, soup
from stepcovnet.stage2.datasets import aux_disk_cache, aux_features
from stepcovnet.stage2.datasets import chart as chart_mod


def _make_chart(
    song_audio: np.ndarray | None, n_steps: int = 8
) -> chart_mod.SelectionChart:
    times = np.arange(n_steps, dtype=np.float64) * 0.25 + 0.10
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    dprev = np.full(n_steps, 0.5, dtype=np.float32)
    dnext = np.full(n_steps, 0.5, dtype=np.float32)
    if n_steps > 0:
        dprev[0] = 0.0
        dnext[-1] = 0.0
    return chart_mod.SelectionChart(
        song_key="s_local_sim",
        difficulty="challenge",
        meter=10,
        bpm=120.0,
        density=2.0,
        times_sec=times,
        beats=beats,
        arrow_codes=np.ones(n_steps, dtype=np.int64),
        delta_beat_prev=dprev,
        delta_beat_next=dnext,
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
        audio_path="",
        _song_audio_loader=(lambda: song_audio) if song_audio is not None else None,
    )


def test_compute_local_audio_sim_features_values_parity_and_grounding() -> None:
    # Build 100 Hz audio with 4 repeated-pitch steps followed by 4 orthogonal evolving steps.
    n_frames, dim = 300, 8
    song_audio = np.zeros((n_frames, dim), dtype=np.float32)
    times = np.arange(8, dtype=np.float64) * 0.25 + 0.10
    vecs = [
        np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32),
        np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32),
        np.array([0, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32),
    ]
    for t_s, v in zip(times, vecs, strict=True):
        c = int(round(t_s * 100.0))
        song_audio[max(0, c - 6) : min(n_frames, c + 12)] = v

    f_direct = motif_audio.compute_local_audio_sim_features(song_audio, times, radius=3)
    assert f_direct.shape == (8, constants.LOCAL_AUDIO_SIM_DIM)
    assert f_direct.dtype == np.float32
    # Repeated steps 1..3 have raw cos1 == 1.0 and positive EMA; orthogonal steps 4..7 have cos1 == 0.0 and negative EMA.
    assert float(f_direct[1:4, 1].min()) == pytest.approx(1.0, abs=1e-5)
    assert float(f_direct[4:8, 1].max()) == pytest.approx(0.0, abs=1e-5)
    assert float(f_direct[3, 5]) > 0.0
    assert float(f_direct[7, 5]) < 0.0

    # Parity with precomputed_post from compute_mert_accent_with_means.
    _, _, post = motif_audio.compute_mert_accent_with_means(song_audio, times, radius=3)
    assert post is not None
    f_pre = motif_audio.compute_local_audio_sim_features(
        None, times, radius=3, precomputed_post=post
    )
    np.testing.assert_allclose(f_pre, f_direct, atol=1e-6)

    # Edge lengths: 0, 1, 2 steps; None/empty audio; zeros/shuffle/invalid corruption.
    assert motif.compute_local_audio_sim_features(song_audio, np.zeros(0)).shape == (
        0,
        constants.LOCAL_AUDIO_SIM_DIM,
    )
    assert np.all(
        motif.compute_local_audio_sim_features(song_audio, np.array([0.5])) == 0.0
    )
    f_two = motif.compute_local_audio_sim_features(song_audio, times[:2], radius=2)
    assert f_two.shape == (2, constants.LOCAL_AUDIO_SIM_DIM)
    assert float(f_two[1, 1]) == pytest.approx(1.0, abs=1e-5)
    assert np.all(motif.compute_local_audio_sim_features(None, times) == 0.0)
    assert np.all(
        motif.compute_local_audio_sim_features(
            np.zeros((0, 4), dtype=np.float32), times
        )
        == 0.0
    )
    assert np.all(
        motif.compute_local_audio_sim_features(
            song_audio, times, audio_corruption=constants.GROUNDING_ZEROS
        )
        == 0.0
    )
    f_shuf = motif.compute_local_audio_sim_features(
        song_audio,
        times,
        radius=3,
        audio_corruption=constants.GROUNDING_SHUFFLE,
        corruption_seed=7,
    )
    assert f_shuf.shape == f_direct.shape
    assert not np.array_equal(f_shuf, f_direct)
    with pytest.raises(ValueError, match="audio_corruption"):
        motif.compute_local_audio_sim_features(
            song_audio, times, audio_corruption="bad"
        )

    # 3D (F, L, D) audio and all-silent / constant audio (std < eps -> zeros).
    aud_3d = np.stack([song_audio, song_audio * 0.5], axis=1)
    f_3d = motif_audio.compute_local_audio_sim_features(aud_3d, times, radius=3)
    assert f_3d.shape == (8, constants.LOCAL_AUDIO_SIM_DIM)
    assert np.all(np.isfinite(f_3d))
    assert float(f_3d[1:4, 1].min()) == pytest.approx(1.0, abs=1e-5)

    silent = np.zeros((n_frames, dim), dtype=np.float32)
    f_silent = motif_audio.compute_local_audio_sim_features(silent, times, radius=3)
    assert np.all(f_silent == 0.0)
    const = np.ones((n_frames, dim), dtype=np.float32)
    f_const = motif_audio.compute_local_audio_sim_features(const, times, radius=3)
    assert np.all(f_const[:, [0, 2, 3, 4, 5]] == 0.0)
    assert float(f_const[1:, 1].min()) == pytest.approx(1.0, abs=1e-5)
    assert motif_audio.compute_post_means(silent, np.zeros(0), radius=3).shape == (
        0,
        dim,
    )


def test_config_aux_features_and_disk_cache_local_audio_sim(
    tmp_path: pathlib.Path,
) -> None:
    ds_off = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_future_rhythm_lookahead=True,
        use_local_audio_sim_input=False,
        audio_radius=3,
    )
    ds_on = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_future_rhythm_lookahead=True,
        use_local_audio_sim_input=True,
        audio_radius=3,
    )
    assert ds_off.local_audio_sim_slice is None
    assert ds_on.aux_dim == ds_off.aux_dim + constants.LOCAL_AUDIO_SIM_DIM
    sl = ds_on.local_audio_sim_slice
    assert sl == (ds_off.aux_dim, ds_on.aux_dim)
    assert all(i in ds_on.audio_aux_indices for i in range(sl[0], sl[1]))

    rng = np.random.default_rng(12)
    aud = rng.standard_normal((300, 8)).astype(np.float32)
    ch = _make_chart(aud, n_steps=8)
    # Create a real dummy audio file so aux_disk_cache.build_cache_key returns non-None.
    wav = tmp_path / "song.ogg"
    wav.write_bytes(b"fake")
    ch = chart_mod.SelectionChart(
        **{
            **{
                k: getattr(ch, k)
                for k in ch.__dataclass_fields__
                if not k.startswith("_") or k == "_song_audio_loader"
            },
            "audio_path": str(wav),
        }
    )

    aux_off = aux_features.build_aux_features(ch, ds_off)
    aux_on = aux_features.build_aux_features(ch, ds_on)
    assert aux_on.shape == (8, ds_on.aux_dim)
    np.testing.assert_array_equal(aux_on[:, : ds_off.aux_dim], aux_off)
    # skip_dynamic_cols=True (free-run inference) matches training local_audio_sim slice.
    aux_skip = aux_features.build_aux_features(ch, ds_on, skip_dynamic_cols=True)
    np.testing.assert_array_equal(aux_skip[:, sl[0] : sl[1]], aux_on[:, sl[0] : sl[1]])

    # Soup compatibility rejects use_local_audio_sim_input mismatch (even with equal aux_dim).
    mc_cfg = config.SelectionModelConfig()
    run_cfg = config.SelectionRunConfig()
    exp_a = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_mert_accent_input=True,
            use_local_audio_sim_input=False,
        ),
        model=mc_cfg,
        run=run_cfg,
    )
    exp_b = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_mert_accent_input=False,
            use_local_audio_sim_input=True,
        ),
        model=mc_cfg,
        run=run_cfg,
    )
    assert exp_a.dataset.aux_dim == exp_b.dataset.aux_dim
    with pytest.raises(ValueError, match="use_local_audio_sim_input"):
        soup._validate_soup_compatibility(
            exp_a,
            {},
            exp_b,
            {},
            ref_path=pathlib.Path("ref.pt"),
            other_path=pathlib.Path("candidate.pt"),
        )
    # Cached hit and corrupted mode on chart helper.
    lsim_cached = ch.get_local_audio_sim_features(radius=3)
    assert lsim_cached is ch.get_local_audio_sim_features(radius=3)
    lsim_zero = ch.get_local_audio_sim_features(
        radius=3, audio_corruption=constants.GROUNDING_ZEROS
    )
    assert np.all(lsim_zero == 0.0)

    # Disk cache isolates use_local_audio_sim_input=True and round-trips cleanly.
    k_off = aux_disk_cache.build_cache_key([ch], ds_off, motif_k=1)
    k_on = aux_disk_cache.build_cache_key([ch], ds_on, motif_k=1)
    assert k_off is not None and k_on is not None and k_off != k_on

    ch2 = chart_mod.SelectionChart(
        **{
            **{
                k: getattr(ch, k)
                for k in ch.__dataclass_fields__
                if not k.startswith("_") or k == "_song_audio_loader"
            },
            "audio_path": str(wav),
        }
    )
    aux_features.precompute_selection_aux(
        [ch2], ds_on, include_ddcl_mert_pooled=False, num_workers=1
    )
    assert ch2._local_audio_sim_cache is not None
    np.testing.assert_allclose(ch2._local_audio_sim_cache[1], lsim_cached, atol=1e-6)

    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    assert aux_disk_cache.save_cached_aux(
        cache_dir, k_on, [ch2], ds_on, motif_k=1, need_pooled=False
    )
    ch3 = chart_mod.SelectionChart(
        **{
            **{
                k: getattr(ch, k)
                for k in ch.__dataclass_fields__
                if not k.startswith("_") or k == "_song_audio_loader"
            },
            "audio_path": str(wav),
        }
    )
    core_hit, _ = aux_disk_cache.try_load_cached_aux(
        cache_dir, k_on, [ch3], ds_on, motif_k=1, need_pooled=False
    )
    assert core_hit is True
    assert ch3._local_audio_sim_cache is not None
    np.testing.assert_array_equal(
        ch3._local_audio_sim_cache[1], ch2._local_audio_sim_cache[1]
    )

    # Base-cache fast-path: if v1 (use_local_audio_sim_input=False) core+pooled
    # cache exists alongside the real .mert.npy sidecar, precompute_selection_aux
    # derives local_audio_sim from cached pooled[:, 1, :] with ZERO raw audio loads,
    # does NOT pollute _ACTIVE_POOLED_MMAPS when want_pooled=False, and persists
    # the derived .core.npz for direct hits on subsequent calls.
    base_dir = tmp_path / "base_aux_cache"
    base_dir.mkdir()
    mert_dir = tmp_path / "mert_sidecars"
    mert_dir.mkdir()
    np.save(mert_dir / "song.mert.npy", aud)
    ds_off_m = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_future_rhythm_lookahead=True,
        use_local_audio_sim_input=False,
        audio_radius=3,
    )
    ds_on_m = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_future_rhythm_lookahead=True,
        use_local_audio_sim_input=True,
        audio_radius=3,
    )
    k_off_m = aux_disk_cache.build_cache_key([ch], ds_off_m, motif_k=1)
    k_on_m = aux_disk_cache.build_cache_key([ch], ds_on_m, motif_k=1)
    assert k_off_m is not None and k_on_m is not None
    ch_base = chart_mod.SelectionChart(
        **{
            **{
                k: getattr(ch, k)
                for k in ch.__dataclass_fields__
                if not k.startswith("_") or k == "_song_audio_loader"
            },
            "audio_path": str(wav),
        }
    )
    aux_features.precompute_selection_aux(
        [ch_base], ds_off_m, include_ddcl_mert_pooled=True, num_workers=1
    )
    assert aux_disk_cache.save_cached_aux(
        base_dir, k_off_m, [ch_base], ds_off_m, motif_k=1, need_pooled=True
    )

    def _forbid_raw_audio() -> np.ndarray:
        raise AssertionError("base-cache fast-path must not read raw song audio")

    old_env = os.environ.get("STEPCOVNET_AUX_CACHE_DIR")
    with aux_disk_cache._ACTIVE_MMAP_LOCK:
        saved_mmaps = dict(aux_disk_cache._ACTIVE_POOLED_MMAPS)
    try:
        for want_pooled in (False, True):
            # Remove derived .core.npz before each sub-case so both exercise Run-1 derivation.
            (base_dir / f"{k_on_m}.core.npz").unlink(missing_ok=True)
            with aux_disk_cache._ACTIVE_MMAP_LOCK:
                aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
            ch_fast = chart_mod.SelectionChart(
                **{
                    **{
                        k: getattr(ch, k)
                        for k in ch.__dataclass_fields__
                        if not k.startswith("_")
                    },
                    "audio_path": str(wav),
                    "_song_audio_loader": _forbid_raw_audio,
                }
            )
            os.environ["STEPCOVNET_AUX_CACHE_DIR"] = str(base_dir)
            aux_features.precompute_selection_aux(
                [ch_fast],
                ds_on_m,
                include_ddcl_mert_pooled=want_pooled,
                force_mmap_pooled=True,
                num_workers=1,
            )
            assert ch_fast._local_audio_sim_cache is not None
            np.testing.assert_allclose(
                ch_fast._local_audio_sim_cache[1], lsim_cached, atol=1e-3
            )
            assert (base_dir / f"{k_on_m}.core.npz").is_file()
            with aux_disk_cache._ACTIVE_MMAP_LOCK:
                n_active_mmaps = len(aux_disk_cache._ACTIVE_POOLED_MMAPS)
            if want_pooled:
                assert ch_fast._ddcl_mert_pooled_cache is not None
                assert n_active_mmaps == 1
            else:
                assert ch_fast._ddcl_mert_pooled_cache is None
                assert n_active_mmaps == 0

        # Run-2 regression check: with derived k_on_m.core.npz already on disk and
        # no duplicate k_on_m.pooled.npy, want_pooled=True must reuse base_key.pooled.npy
        # directly with ZERO raw audio loads and without duplicating .pooled.npy.
        assert not (base_dir / f"{k_on_m}.pooled.npy").exists()
        ch_run2 = chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(ch, k)
                    for k in ch.__dataclass_fields__
                    if not k.startswith("_")
                },
                "audio_path": str(wav),
                "_song_audio_loader": _forbid_raw_audio,
            }
        )
        aux_features.precompute_selection_aux(
            [ch_run2],
            ds_on_m,
            include_ddcl_mert_pooled=True,
            force_mmap_pooled=True,
            num_workers=1,
        )
        assert ch_run2._local_audio_sim_cache is not None
        assert ch_run2._ddcl_mert_pooled_cache is not None
        assert not (base_dir / f"{k_on_m}.pooled.npy").exists()
        np.testing.assert_allclose(
            ch_run2._local_audio_sim_cache[1], lsim_cached, atol=1e-3
        )

        # Run-2 fallback when base_key.pooled.npy is absent falls back cleanly to cold miss.
        miss_pooled_dir = tmp_path / "run2_miss_pooled"
        miss_pooled_dir.mkdir()
        aux_disk_cache.save_cached_aux(
            miss_pooled_dir, k_on_m, [ch_run2], ds_on_m, motif_k=1, need_pooled=False
        )
        ch_run2_miss = chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(ch, k)
                    for k in ch.__dataclass_fields__
                    if not k.startswith("_") or k == "_song_audio_loader"
                },
                "audio_path": str(wav),
            }
        )
        os.environ["STEPCOVNET_AUX_CACHE_DIR"] = str(miss_pooled_dir)
        aux_features.precompute_selection_aux(
            [ch_run2_miss],
            ds_on_m,
            include_ddcl_mert_pooled=True,
            num_workers=1,
        )
        assert ch_run2_miss._ddcl_mert_pooled_cache is not None

        # Multi-chart same-song (hits n_frames_by_song cache), 0-step chart,
        # missing sidecar with in-bounds audio, and missing sidecar with None audio.
        edge_dir = tmp_path / "edge_base_cache"
        edge_dir.mkdir()
        ch_empty = _make_chart(aud, n_steps=0)
        ch_empty = chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(ch_empty, k)
                    for k in ch_empty.__dataclass_fields__
                    if not k.startswith("_") or k == "_song_audio_loader"
                },
                "audio_path": str(wav),
            }
        )
        ch_dup = chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(ch, k)
                    for k in ch.__dataclass_fields__
                    if not k.startswith("_") or k == "_song_audio_loader"
                },
                "difficulty": "hard",
                "audio_path": str(wav),
            }
        )
        edge_charts = [ch_empty, ch_base, ch_dup]
        k_edge_off = aux_disk_cache.build_cache_key(edge_charts, ds_off_m, motif_k=1)
        assert k_edge_off is not None
        aux_features.precompute_selection_aux(
            edge_charts, ds_off_m, include_ddcl_mert_pooled=True, num_workers=1
        )
        aux_disk_cache.save_cached_aux(
            edge_dir, k_edge_off, edge_charts, ds_off_m, motif_k=1, need_pooled=True
        )
        os.environ["STEPCOVNET_AUX_CACHE_DIR"] = str(edge_dir)
        edge_fast = [
            chart_mod.SelectionChart(
                **{
                    **{
                        k: getattr(c, k)
                        for k in c.__dataclass_fields__
                        if not k.startswith("_")
                    },
                    "audio_path": str(wav),
                    "_song_audio_loader": _forbid_raw_audio,
                }
            )
            for c in edge_charts
        ]
        aux_features.precompute_selection_aux(
            edge_fast, ds_on_m, include_ddcl_mert_pooled=False, num_workers=1
        )
        assert all(c._local_audio_sim_cache is not None for c in edge_fast)

        # Missing sidecar (n_frames is None) with in-bounds song_aud & with song_aud=None.
        noside_dir = tmp_path / "noside_base_cache"
        noside_dir.mkdir()
        k_ns_off = aux_disk_cache.build_cache_key([ch], ds_off, motif_k=1)
        assert k_ns_off is not None
        ch_ns_ref = chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(ch, k)
                    for k in ch.__dataclass_fields__
                    if not k.startswith("_") or k == "_song_audio_loader"
                },
                "audio_path": str(wav),
            }
        )
        aux_features.precompute_selection_aux(
            [ch_ns_ref], ds_off, include_ddcl_mert_pooled=True, num_workers=1
        )
        aux_disk_cache.save_cached_aux(
            noside_dir, k_ns_off, [ch_ns_ref], ds_off, motif_k=1, need_pooled=True
        )
        os.environ["STEPCOVNET_AUX_CACHE_DIR"] = str(noside_dir)
        for loader_fn in (lambda: aud, None):
            k_ns_on = aux_disk_cache.build_cache_key([ch], ds_on, motif_k=1)
            assert k_ns_on is not None
            (noside_dir / f"{k_ns_on}.core.npz").unlink(missing_ok=True)
            ch_ns = chart_mod.SelectionChart(
                **{
                    **{
                        k: getattr(ch, k)
                        for k in ch.__dataclass_fields__
                        if not k.startswith("_")
                    },
                    "audio_path": str(wav),
                    "_song_audio_loader": loader_fn,
                }
            )
            aux_features.precompute_selection_aux(
                [ch_ns], ds_on, include_ddcl_mert_pooled=False, num_workers=1
            )
            assert ch_ns._local_audio_sim_cache is not None

        os.environ["STEPCOVNET_AUX_CACHE_DIR"] = str(base_dir)

        # Partial-hit cleanup: base_core_hit=False + base_pooled_hit=True with
        # want_pooled=False must clear _ddcl_mert_pooled_cache rather than leaking it.
        (base_dir / f"{k_on_m}.core.npz").unlink(missing_ok=True)
        (base_dir / f"{k_off_m}.core.npz").unlink(missing_ok=True)
        ch_partial = chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(ch, k)
                    for k in ch.__dataclass_fields__
                    if not k.startswith("_") or k == "_song_audio_loader"
                },
                "audio_path": str(wav),
            }
        )
        aux_features.precompute_selection_aux(
            [ch_partial], ds_on_m, include_ddcl_mert_pooled=False, num_workers=1
        )
        assert ch_partial._ddcl_mert_pooled_cache is None
        assert ch_partial._local_audio_sim_cache is not None

        # End-of-song OOB boundary parity & radius=0 fallback parity.
        oob_dir = tmp_path / "oob_aux_cache"
        oob_dir.mkdir()
        times_oob = np.array(
            [0.10, 0.35, 0.60, 0.85, 1.10, 1.35, 2.95, 2.99], dtype=np.float64
        )
        ch_oob_ref = chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(ch, k)
                    for k in ch.__dataclass_fields__
                    if not k.startswith("_") or k == "_song_audio_loader"
                },
                "times_sec": times_oob,
                "audio_path": str(wav),
            }
        )
        expected_oob = motif_audio.compute_local_audio_sim_features(
            aud, times_oob, radius=3
        )
        k_oob_off = aux_disk_cache.build_cache_key([ch_oob_ref], ds_off_m, motif_k=1)
        assert k_oob_off is not None
        aux_features.precompute_selection_aux(
            [ch_oob_ref], ds_off_m, include_ddcl_mert_pooled=True, num_workers=1
        )
        assert aux_disk_cache.save_cached_aux(
            oob_dir, k_oob_off, [ch_oob_ref], ds_off_m, motif_k=1, need_pooled=True
        )
        ch_oob_fast = chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(ch, k)
                    for k in ch.__dataclass_fields__
                    if not k.startswith("_") or k == "_song_audio_loader"
                },
                "times_sec": times_oob,
                "audio_path": str(wav),
            }
        )
        os.environ["STEPCOVNET_AUX_CACHE_DIR"] = str(oob_dir)
        aux_features.precompute_selection_aux(
            [ch_oob_fast], ds_on_m, include_ddcl_mert_pooled=False, num_workers=1
        )
        assert ch_oob_fast._local_audio_sim_cache is not None
        np.testing.assert_allclose(
            ch_oob_fast._local_audio_sim_cache[1], expected_oob, atol=1e-3
        )

        # radius=0 skips base-cache fast-path and matches direct compute_local_audio_sim_features.
        ds_r0_off = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            data_root=str(tmp_path),
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            mert_features_dir=str(mert_dir),
            use_local_audio_sim_input=False,
            audio_radius=0,
        )
        ds_r0_on = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            data_root=str(tmp_path),
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            mert_features_dir=str(mert_dir),
            use_local_audio_sim_input=True,
            audio_radius=0,
        )
        ch_r0 = chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(ch, k)
                    for k in ch.__dataclass_fields__
                    if not k.startswith("_") or k == "_song_audio_loader"
                },
                "audio_path": str(wav),
            }
        )
        k_r0_off = aux_disk_cache.build_cache_key([ch_r0], ds_r0_off, motif_k=1)
        assert k_r0_off is not None
        aux_features.precompute_selection_aux(
            [ch_r0], ds_r0_off, include_ddcl_mert_pooled=True, num_workers=1
        )
        aux_disk_cache.save_cached_aux(
            oob_dir, k_r0_off, [ch_r0], ds_r0_off, motif_k=1, need_pooled=True
        )
        ch_r0_on = chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(ch, k)
                    for k in ch.__dataclass_fields__
                    if not k.startswith("_") or k == "_song_audio_loader"
                },
                "audio_path": str(wav),
            }
        )
        aux_features.precompute_selection_aux(
            [ch_r0_on], ds_r0_on, include_ddcl_mert_pooled=False, num_workers=1
        )
        expected_r0 = motif_audio.compute_local_audio_sim_features(
            aud, ch.times_sec, radius=0
        )
        assert ch_r0_on._local_audio_sim_cache is not None
        np.testing.assert_allclose(
            ch_r0_on._local_audio_sim_cache[1], expected_r0, atol=1e-6
        )
    finally:
        with aux_disk_cache._ACTIVE_MMAP_LOCK:
            aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
            aux_disk_cache._ACTIVE_POOLED_MMAPS.update(saved_mmaps)
        if old_env is None:
            os.environ.pop("STEPCOVNET_AUX_CACHE_DIR", None)
        else:
            os.environ["STEPCOVNET_AUX_CACHE_DIR"] = old_env

    # peek_song_audio_n_frames edge cases: non-MERT, secondary suffix min, corrupt file.
    ds_mel = config.SelectionDatasetConfig(
        training_index_path="dummy.json", audio_feature_type=constants.AUDIO_TYPE_MEL
    )
    assert aux_disk_cache._core.peek_song_audio_n_frames(ch, ds_mel, [], "") is None
    np.save(mert_dir / "song.sec.npy", aud[:250])
    ds_sec = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        secondary_mert_file_suffix=".sec.npy",
    )
    assert aux_disk_cache._core.peek_song_audio_n_frames(ch, ds_sec, [], "") == 250
    ds_sec_miss = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        secondary_mert_file_suffix=".missing.npy",
    )
    assert aux_disk_cache._core.peek_song_audio_n_frames(ch, ds_sec_miss, [], "") == 300
    ds_prim_miss = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(tmp_path / "no_such_dir"),
    )
    assert (
        aux_disk_cache._core.peek_song_audio_n_frames(ch, ds_prim_miss, [], "") is None
    )
    bad_npy = mert_dir / "corrupt.npy"
    bad_npy.write_bytes(b"not-a-valid-npy")
    assert aux_disk_cache._core._peek_npy_first_dim(str(bad_npy)) is None
    assert aux_disk_cache._core._peek_npy_first_dim("") is None

    # Save fails cleanly when _local_audio_sim_cache is absent; load rejects bad shape.
    ch2._local_audio_sim_cache = None
    assert aux_disk_cache.save_cached_aux(
        tmp_path / "missing_lsim", k_on, [ch2], ds_on, motif_k=1, need_pooled=False
    ) == (False, False)
    core_npz = next(cache_dir.glob(f"{k_on}*.npz"))
    with np.load(core_npz) as raw_npz:
        bad_payload = {k: raw_npz[k] for k in raw_npz.files}
    bad_payload["local_audio_sim"] = np.zeros((1, 1), dtype=np.float32)
    np.savez(core_npz, **bad_payload)
    assert aux_disk_cache.try_load_cached_aux(
        cache_dir, k_on, [ch3], ds_on, motif_k=1, need_pooled=False
    ) == (False, True)


def test_motif_local_sim_vectorized_parity_and_no_step_loops() -> None:
    """Verify exact EMA/run-length parity and guard against Python step loops."""
    import ast
    import inspect

    from stepcovnet.stage2 import motif_local_sim as mls

    rng = np.random.default_rng(101)
    n_steps = 64
    times = np.cumsum(rng.choice([0.01, 0.15, 0.25, 2.5], size=n_steps))
    audio = rng.standard_normal((int(times[-1] * 100) + 20, 8)).astype(np.float32)
    lsim = mls.compute_local_audio_sim_features(audio, times, radius=3)
    ema_ref = np.zeros(n_steps, dtype=np.float32)
    ema_val = 0.0
    for i in range(1, n_steps):
        ema_val = 0.6 * ema_val + 0.4 * float(lsim[i, 0])
        ema_ref[i] = ema_val
    np.testing.assert_allclose(lsim[:, 5], ema_ref, atol=1e-6)

    stems = rng.standard_normal((80, 48, 36)).astype(np.float32)
    stems[4, 2, 1] = np.nan
    beats = np.sort(rng.uniform(0.0, 79.0, n_steps))
    dsim = mls.compute_drum_local_sim_features(stems, beats)
    assert np.all(np.isfinite(dsim))
    dema_ref = np.zeros(n_steps, dtype=np.float32)
    ema_val = 0.0
    for i in range(1, n_steps):
        ema_val = 0.6 * ema_val + 0.4 * float(dsim[i, 0])
        dema_ref[i] = ema_val
    np.testing.assert_allclose(dsim[:, 5], dema_ref, atol=1e-6)

    chroma = np.abs(rng.standard_normal((12, int(times[-1] * 100) + 50))).astype(
        np.float32
    )
    chroma[:, 10:15] = 0.0
    csim = mls.compute_chroma_contour_sim_features(chroma, times)
    assert np.all(np.isfinite(csim))
    assert float(csim[:, 5].min()) >= 0.0
    assert float(csim[:, 5].max()) <= 1.0

    for fn in (
        mls.compute_local_audio_sim_features,
        mls.compute_drum_local_sim_features,
        mls.compute_chroma_contour_sim_features,
    ):
        tree = ast.parse(inspect.getsource(fn))
        loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While))]
        assert loops == [], f"{fn.__name__} reintroduced Python loop(s)"


def test_motif_local_sim_chroma_resolver_and_short_edge_branches(
    tmp_path: pathlib.Path,
) -> None:
    """Cover non-existent dir, unique sibling, corrupt/bad-shape sidecar, and n_steps=2."""
    from stepcovnet.stage2 import motif_local_sim as mls

    # Missing parent directory returns None cleanly.
    assert mls.resolve_chroma_path(tmp_path / "does_not_exist" / "song.ogg") is None

    # Single differently-named *.chroma.npy sibling resolves; two siblings return None.
    sib_dir = tmp_path / "sib"
    sib_dir.mkdir()
    sib_a = sib_dir / "track_a.chroma.npy"
    np.save(sib_a, np.zeros((12, 8), dtype=np.float32))
    assert mls.resolve_chroma_path(sib_dir / "other_name.ogg") == sib_a
    np.save(sib_dir / "track_b.chroma.npy", np.zeros((12, 8), dtype=np.float32))
    assert mls.resolve_chroma_path(sib_dir / "other_name.ogg") is None

    # Corrupt sidecar and wrong-shape sidecar fall through cleanly to None (missing audio).
    bad_dir = tmp_path / "bad_chroma"
    bad_dir.mkdir()
    bad_audio = bad_dir / "song.ogg"
    bad_sidecar = bad_dir / "song.chroma.npy"
    bad_sidecar.write_bytes(b"not-a-valid-npy")
    assert mls.resolve_song_chroma(bad_audio) is None
    np.save(bad_sidecar, np.zeros((4, 8), dtype=np.float32))
    assert mls.resolve_song_chroma(bad_audio) is None

    # n_steps == 2 takes the len <= 2 branch in compute_chroma_contour_sim_features.
    chroma = np.ones((12, 40), dtype=np.float32)
    out2 = mls.compute_chroma_contour_sim_features(
        chroma, np.array([0.05, 0.25], dtype=np.float64)
    )
    assert out2.shape == (2, constants.CHROMA_CONTOUR_SIM_DIM)
    assert np.all(out2[:, 2] == 0.0)


def test_derive_local_oob_song_audio_cache_hit_and_miss(
    tmp_path: pathlib.Path,
) -> None:
    """Exercise both miss and hit branches of last_oob_song_key cache in Pass 1."""
    rng = np.random.default_rng(19)
    aud = rng.standard_normal((300, 8)).astype(np.float32)
    wav = tmp_path / "song_oob.ogg"
    wav.write_bytes(b"fake")
    mert_dir = tmp_path / "mert_oob"
    mert_dir.mkdir()
    np.save(mert_dir / "song_oob.mert.npy", aud)
    cache_dir = tmp_path / "oob_cache_dir"
    cache_dir.mkdir()

    ds_off = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_future_rhythm_lookahead=True,
        use_local_audio_sim_input=False,
        audio_radius=3,
    )
    ds_on = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_future_rhythm_lookahead=True,
        use_local_audio_sim_input=True,
        audio_radius=3,
    )
    times_oob = np.array([0.10, 0.35, 2.95, 2.99], dtype=np.float64)

    def _clone_oob(diff: str, loader) -> chart_mod.SelectionChart:
        base = _make_chart(aud, n_steps=4)
        return chart_mod.SelectionChart(
            **{
                **{
                    k: getattr(base, k)
                    for k in base.__dataclass_fields__
                    if not k.startswith("_")
                },
                "song_key": "s_oob_cache",
                "difficulty": diff,
                "times_sec": times_oob,
                "audio_path": str(wav),
                "_song_audio_loader": loader,
            }
        )

    ref_charts = [_clone_oob("challenge", lambda: aud), _clone_oob("hard", lambda: aud)]
    k_off = aux_disk_cache.build_cache_key(ref_charts, ds_off, motif_k=1)
    assert k_off is not None
    aux_features.precompute_selection_aux(
        ref_charts, ds_off, include_ddcl_mert_pooled=True, num_workers=1
    )
    assert aux_disk_cache.save_cached_aux(
        cache_dir, k_off, ref_charts, ds_off, motif_k=1, need_pooled=True
    ) == (True, True)

    load_calls = 0

    def _counting_loader() -> np.ndarray:
        nonlocal load_calls
        load_calls += 1
        return aud

    test_charts = [
        _clone_oob("challenge", _counting_loader),
        _clone_oob("hard", _counting_loader),
    ]
    old_env = os.environ.get("STEPCOVNET_AUX_CACHE_DIR")
    with aux_disk_cache._ACTIVE_MMAP_LOCK:
        saved_mmaps = dict(aux_disk_cache._ACTIVE_POOLED_MMAPS)
    try:
        os.environ["STEPCOVNET_AUX_CACHE_DIR"] = str(cache_dir)
        aux_features.precompute_selection_aux(
            test_charts, ds_on, include_ddcl_mert_pooled=False, num_workers=1
        )
    finally:
        with aux_disk_cache._ACTIVE_MMAP_LOCK:
            aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
            aux_disk_cache._ACTIVE_POOLED_MMAPS.update(saved_mmaps)
        if old_env is None:
            os.environ.pop("STEPCOVNET_AUX_CACHE_DIR", None)
        else:
            os.environ["STEPCOVNET_AUX_CACHE_DIR"] = old_env

    # Two consecutive OOB charts with identical song_key: 1 miss + 1 hit.
    assert load_calls == 1
    expected = motif_audio.compute_local_audio_sim_features(aud, times_oob, radius=3)
    for ch in test_charts:
        assert ch._local_audio_sim_cache is not None
        np.testing.assert_allclose(ch._local_audio_sim_cache[1], expected, atol=1e-3)
