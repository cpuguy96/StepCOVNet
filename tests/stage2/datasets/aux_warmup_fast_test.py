from __future__ import annotations

import pathlib
from typing import Any

import numpy as np

from stepcovnet.stage2 import config, constants, motif_audio, motif_index
from stepcovnet.stage2.datasets import aux_features
from stepcovnet.stage2.datasets import chart as chart_mod


def _ref_motif_win_emb(song_audio: np.ndarray, centers: np.ndarray) -> np.ndarray:
    n_frames = int(song_audio.shape[0])
    win_offs = np.arange(-5, 6, dtype=np.int64)
    u_centers, inv_c = np.unique(centers, return_inverse=True)
    u_grid = np.clip(
        u_centers[:, np.newaxis] + win_offs[np.newaxis, :], 0, n_frames - 1
    )
    u_chunk = song_audio[u_grid].mean(axis=1, dtype=np.float32)
    if u_chunk.ndim == 3:
        u_chunk = motif_audio._l2_normalize_rows(u_chunk).reshape(
            int(u_centers.shape[0]), -1
        )
    u_emb = motif_audio._l2_normalize_rows(u_chunk)
    return u_emb[inv_c].reshape(*centers.shape, -1)


def test_compute_song_motif_embeddings_2d_and_3d_bit_exact() -> None:
    rng = np.random.default_rng(7)
    for shape, dtype in (((120, 64), np.float16), ((80, 2, 32), np.float16)):
        arr = rng.standard_normal(shape).astype(dtype)
        centers = rng.integers(0, shape[0], size=(5, 45), dtype=np.int64)
        ref = _ref_motif_win_emb(arr, centers)
        got_table = motif_index.compute_song_motif_embeddings(arr)
        got = got_table[centers]
        np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-5)

    empty = motif_index.compute_song_motif_embeddings(
        np.zeros((0, 16), dtype=np.float16)
    )
    assert empty.shape == (0, 16)


def test_compute_causal_motif_index_precomputed_and_loop_parity() -> None:
    rng = np.random.default_rng(99)
    n_frames, n_steps = 400, 90
    audio = rng.standard_normal((n_frames, 32)).astype(np.float16)
    times = np.sort(rng.uniform(0.1, 3.8, size=n_steps))
    beats = times * (132.0 / 60.0)
    bp = np.mod(beats, 1.0).astype(np.float32)
    dp = np.diff(beats, prepend=0.0).astype(np.float32)
    dn = np.diff(beats, append=beats[-1] + 0.5).astype(np.float32)

    song_embs = motif_index.compute_song_motif_embeddings(audio)
    idx_loop = motif_index.compute_causal_motif_index(
        audio, times, beats, bp, dp, dn, 132.0, top_k=5, fallback_min_lag_beats=2.0
    )
    idx_pre = motif_index.compute_causal_motif_index(
        audio,
        times,
        beats,
        bp,
        dp,
        dn,
        132.0,
        top_k=5,
        fallback_min_lag_beats=2.0,
        precomputed_win_embs=song_embs,
    )
    np.testing.assert_array_equal(idx_pre.match_idx, idx_loop.match_idx)
    np.testing.assert_allclose(idx_pre.match_sim, idx_loop.match_sim, atol=1e-6)
    assert idx_pre.cand_idx is not None and idx_loop.cand_idx is not None
    np.testing.assert_array_equal(idx_pre.cand_idx, idx_loop.cand_idx)
    assert idx_pre.cand_sim is not None and idx_loop.cand_sim is not None
    np.testing.assert_allclose(idx_pre.cand_sim, idx_loop.cand_sim, atol=1e-6)


def test_precompute_selection_aux_materializes_mmap_and_shares_motif_table(
    tmp_path: pathlib.Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("STEPCOVNET_AUX_CACHE_DIR", "0")
    rng = np.random.default_rng(123)
    raw = rng.standard_normal((300, 32)).astype(np.float16)
    npy_path = tmp_path / "song.muq.npy"
    np.save(npy_path, raw)

    load_calls = {"n": 0}

    def _mmap_loader() -> np.ndarray:
        load_calls["n"] += 1
        return np.load(npy_path, mmap_mode="r")

    charts: list[chart_mod.SelectionChart] = []
    for diff, n_steps in (("Easy", 40), ("Hard", 75), ("Challenge", 110)):
        times = np.sort(rng.uniform(0.1, 2.8, size=n_steps))
        beats = times * (140.0 / 60.0)
        charts.append(
            chart_mod.SelectionChart(
                song_key="s_mmap",
                difficulty=diff,
                meter=8,
                bpm=140.0,
                density=4.0,
                times_sec=times,
                beats=beats,
                arrow_codes=np.zeros((n_steps,), dtype=np.int64),
                delta_beat_prev=np.diff(beats, prepend=0.0).astype(np.float32),
                delta_beat_next=np.diff(beats, append=beats[-1] + 0.5).astype(
                    np.float32
                ),
                beat_phase=np.mod(beats, 1.0).astype(np.float32),
                hold_states=np.zeros((n_steps, 4), dtype=np.float32),
                audio_path="",
                _song_audio_loader=_mmap_loader,
            )
        )
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_motif_input=True,
        motif_version=3,
    )
    aux_features.precompute_selection_aux(charts, ds_cfg, num_workers=1)
    assert load_calls["n"] == 1
    for ch in charts:
        assert ch._mert_accent_cache is not None
        assert ch._sustain_to_next_cache is not None
        assert ch._motif_index_cache is not None
        ref_m = motif_index.compute_causal_motif_index(
            raw,
            ch.times_sec,
            ch.beats,
            ch.beat_phase,
            ch.delta_beat_prev,
            ch.delta_beat_next,
            ch.bpm,
            min_lag_beats=ds_cfg.motif_min_lag_beats,
            min_sim=ds_cfg.motif_min_sim,
            top_k=int(ds_cfg.motif_top_k or constants.DEFAULT_MOTIF_V3_TOP_K),
            fallback_min_lag_beats=ds_cfg.active_motif_fallback_min_lag_beats,
            fallback_min_sim=motif_index.DEFAULT_MOTIF_FALLBACK_MIN_SIM,
        )
        got_m = ch._motif_index_cache[1]
        np.testing.assert_array_equal(got_m.match_idx, ref_m.match_idx)
        np.testing.assert_allclose(got_m.match_sim, ref_m.match_sim, atol=1e-6)
