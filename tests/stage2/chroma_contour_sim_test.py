"""Tests for 6-dim Klein-4-invariant chroma_contour_sim Stage-2B features."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from stepcovnet.generator import presets, selection_audio
from stepcovnet.musicality import audio as musicality_audio
from stepcovnet.stage2 import (
    config,
    constants,
    motif,
    motif_audio,
    motif_local_sim,
    soup,
    teacher_cache,
)
from stepcovnet.stage2.datasets import aux_disk_cache, aux_features
from stepcovnet.stage2.datasets import chart as chart_mod


def _make_chroma_from_pcs(
    pcs: list[int],
    *,
    frames_per_step: int = 20,
    silence_steps: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic ``(12, T)`` chroma and aligned ``times_sec`` at 100.227 Hz."""
    sr, hop = 22050, 220
    fps = float(sr) / float(hop)
    n_steps = len(pcs)
    n_frames = n_steps * frames_per_step + 10
    chroma = np.zeros((12, n_frames), dtype=np.float32)
    times = np.zeros((n_steps,), dtype=np.float64)
    for idx, pc in enumerate(pcs):
        f_start = idx * frames_per_step + 2
        times[idx] = float(f_start) / fps
        if idx in silence_steps:
            continue
        f_end = f_start + frames_per_step
        chroma[pc % 12, f_start:f_end] = 1.0
        chroma[(pc + 7) % 12, f_start:f_end] = 0.25
    return chroma, times


def _make_chart(
    times_sec: np.ndarray,
    *,
    audio_path: str = "",
    chroma: np.ndarray | None = None,
    disallow_sibling_chroma: bool = False,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = True,
    song_audio: np.ndarray | None = None,
) -> chart_mod.SelectionChart:
    n = int(times_sec.shape[0])
    beats = times_sec * 2.0
    dp = np.zeros((n,), dtype=np.float32)
    dn = np.zeros((n,), dtype=np.float32)
    if n > 1:
        diffs = np.diff(beats).astype(np.float32)
        dp[1:] = diffs
        dn[:-1] = diffs
    rng = np.random.default_rng(7)
    codes = rng.integers(1, 64, size=(n,), dtype=np.int64)
    return chart_mod.SelectionChart(
        song_key="song_a",
        difficulty="challenge",
        meter=12,
        bpm=120.0,
        density=2.0,
        times_sec=times_sec,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=dp,
        delta_beat_next=dn,
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=np.zeros((n, constants.N_PANELS), dtype=np.float32),
        audio_path=audio_path,
        stems48_44k=stems48_44k,
        disallow_sibling_stems48=disallow_sibling_stems48,
        chroma=chroma,
        disallow_sibling_chroma=disallow_sibling_chroma,
        _song_audio_loader=(lambda: song_audio) if song_audio is not None else None,
    )


def test_chroma_contour_sim_math_symmetries_and_edge_cases() -> None:
    # Ascending chromatic run followed by repeat and descending leap.
    pcs_asc = [0, 1, 2, 3, 3, 8, 7, 6, 5]
    chroma, times = _make_chroma_from_pcs(pcs_asc)
    feats = motif_local_sim.compute_chroma_contour_sim_features(chroma, times)

    assert feats.shape == (len(pcs_asc), constants.CHROMA_CONTOUR_SIM_DIM)
    assert feats.dtype == np.float32
    assert np.all(np.isfinite(feats))

    # Repeated pitch at index 4 has cosine similarity 1.0 and 0 abs_dp.
    assert np.isclose(feats[4, 1], 1.0, atol=1e-5)
    assert feats[4, 0] > feats[5, 0]  # repeat z-score > leap z-score
    assert feats[4, 4] < feats[5, 4]  # repeat abs_dp_z < leap abs_dp_z
    # Lookahead col 3 equals prev1_z col 0 shifted left by 1.
    np.testing.assert_allclose(feats[:-1, 3], feats[1:, 0], atol=1e-6)
    assert feats[-1, 3] == 0.0
    # Monotonic ascending run lengths at indices 1,2,3 -> 1/8, 2/8, 3/8; reset on repeat.
    np.testing.assert_allclose(
        feats[:5, 5], [0.0, 1.0 / 8.0, 2.0 / 8.0, 3.0 / 8.0, 0.0], atol=1e-6
    )

    # Transposition invariance (roll along 12 pitch-class bins).
    rolled = np.roll(chroma, shift=5, axis=0)
    feats_rolled = motif_local_sim.compute_chroma_contour_sim_features(rolled, times)
    np.testing.assert_allclose(feats_rolled, feats, atol=1e-5)

    # Pitch-inversion symmetry on pure monotonic runs (ascending vs descending).
    pcs_up = [0, 1, 2, 3, 4, 5]
    pcs_dn = [5, 4, 3, 2, 1, 0]
    ch_up, t_up = _make_chroma_from_pcs(pcs_up)
    ch_dn, t_dn = _make_chroma_from_pcs(pcs_dn)
    f_up = motif_audio.compute_chroma_contour_sim_features(ch_up, t_up)
    f_dn = motif_audio.compute_chroma_contour_sim_features(ch_dn, t_dn)
    np.testing.assert_allclose(f_up[:, 5], f_dn[:, 5], atol=1e-6)
    np.testing.assert_allclose(f_up[:, 4], f_dn[:, 4], atol=1e-6)

    # Large dt gap resets monotonic run counter.
    times_gap = times.copy()
    times_gap[3:] += 5.0
    f_gap = motif.compute_chroma_contour_sim_features(chroma, times_gap)
    assert f_gap[3, 5] == 0.0

    # Silent frames and NaN/Inf values are sanitized cleanly.
    ch_bad, t_bad = _make_chroma_from_pcs(pcs_asc, silence_steps=(2,))
    ch_bad[0, 5] = np.nan
    ch_bad[1, 6] = np.inf
    f_bad = motif_local_sim.compute_chroma_contour_sim_features(ch_bad, t_bad)
    assert np.all(np.isfinite(f_bad))
    assert f_bad[2, 1] == 0.0
    assert f_bad[2, 5] == 0.0

    # Degenerate inputs and grounding modes.
    assert np.all(motif.compute_chroma_contour_sim_features(None, times) == 0.0)
    assert np.all(
        motif.compute_chroma_contour_sim_features(chroma.T, times) == 0.0
    )  # (T, 12) rejected
    assert np.all(motif.compute_chroma_contour_sim_features(chroma, times[:1]) == 0.0)
    assert np.all(motif.compute_chroma_contour_sim_features(chroma, times, sr=0) == 0.0)
    assert np.all(
        motif.compute_chroma_contour_sim_features(
            chroma, times, audio_corruption=constants.GROUNDING_ZEROS
        )
        == 0.0
    )
    f_shuf = motif.compute_chroma_contour_sim_features(
        chroma, times, audio_corruption=constants.GROUNDING_SHUFFLE, corruption_seed=11
    )
    assert f_shuf.shape == feats.shape
    assert not np.allclose(f_shuf, feats)
    with pytest.raises(ValueError, match="audio_corruption"):
        motif.compute_chroma_contour_sim_features(
            chroma, times, audio_corruption="invalid"
        )


def test_config_backward_compat_klein4_invariance_and_soup_guard() -> None:
    ds_off = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=True,
    )
    ds_on = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=True,
        use_chroma_contour_sim_input=True,
    )
    assert ds_off.use_chroma_contour_sim_input is False
    assert ds_off.chroma_contour_sim_slice is None
    assert ds_on.aux_dim == ds_off.aux_dim + constants.CHROMA_CONTOUR_SIM_DIM

    c_sl = ds_on.chroma_contour_sim_slice
    d_sl = ds_on.drum_local_sim_slice
    l_sl = ds_on.local_audio_sim_slice
    assert c_sl is not None and d_sl is not None and l_sl is not None
    assert l_sl[1] == d_sl[0]
    assert d_sl[1] == c_sl[0]
    assert c_sl[1] == ds_on.aux_dim
    assert all(i in ds_on.audio_aux_indices for i in range(c_sl[0], c_sl[1]))
    assert aux_features._aux_cache_key(ds_off, 0) != aux_features._aux_cache_key(
        ds_on, 0
    )

    chroma, times = _make_chroma_from_pcs([0, 2, 4, 4, 7, 9, 11, 0])
    ch = _make_chart(times, chroma=chroma)

    # Exact bit-for-bit Klein-4 invariance under e, H, V, HV.
    ref_aux = aux_features.build_aux_features(ch, ds_on, mirror_mode=0)
    ref_chroma = ref_aux[:, c_sl[0] : c_sl[1]]
    assert np.any(ref_chroma != 0.0)
    for mode in constants.MIRROR_MODES:
        aux_m = aux_features.build_aux_features(ch, ds_on, mirror_mode=mode)
        np.testing.assert_array_equal(aux_m[:, c_sl[0] : c_sl[1]], ref_chroma)

    # Existing leading columns stay bit-identical when use_chroma_contour_sim_input toggles.
    aux_off = aux_features.build_aux_features(ch, ds_off, mirror_mode=0)
    np.testing.assert_array_equal(ref_aux[:, : ds_off.aux_dim], aux_off)

    # Soup guard rejects mismatched use_chroma_contour_sim_input checkpoints
    # even when total aux_dim happens to match.
    exp_a = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_mert_accent_input=True,
            use_chroma_contour_sim_input=False,
        ),
        model=config.SelectionModelConfig(model_type="k4_itgpt"),
        run=config.SelectionRunConfig(),
    )
    exp_b = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_mert_accent_input=False,
            use_chroma_contour_sim_input=True,
        ),
        model=config.SelectionModelConfig(model_type="k4_itgpt"),
        run=config.SelectionRunConfig(),
    )
    assert exp_a.dataset.aux_dim == exp_b.dataset.aux_dim
    with pytest.raises(ValueError, match="use_chroma_contour_sim_input"):
        soup._validate_soup_compatibility(
            exp_a,
            {},
            exp_b,
            {},
            ref_path=pathlib.Path("a.pt"),
            other_path=pathlib.Path("b.pt"),
        )


def test_live_generator_parity_and_single_extraction_per_song(
    tmp_path: pathlib.Path,
) -> None:
    # Synthesize a real mono .wav with shifting musical pitches.
    sr = 22050
    seg_sec = 0.5
    freqs = [261.63, 293.66, 329.63, 329.63, 392.00, 349.23, 329.63, 261.63]
    chunks = []
    times_list = []
    for i, f in enumerate(freqs):
        t = np.arange(int(sr * seg_sec), dtype=np.float32) / float(sr)
        chunks.append((0.5 * np.sin(2.0 * np.pi * f * t)).astype(np.float32))
        times_list.append(i * seg_sec + 0.05)
    wav_path = tmp_path / "melody.wav"
    sf.write(str(wav_path), np.concatenate(chunks), sr)
    times = np.asarray(times_list, dtype=np.float64)

    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        use_chroma_contour_sim_input=True,
    )
    exp = config.SelectionExperimentConfig(
        dataset=ds_cfg,
        model=config.SelectionModelConfig(model_type="k4_itgpt"),
        run=config.SelectionRunConfig(),
    )
    assert selection_audio.arrow_model_requires_chroma(SimpleNamespace(experiment=exp))
    assert not selection_audio.arrow_model_requires_chroma(
        SimpleNamespace(
            experiment=config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(training_index_path="dummy.json"),
                model=config.SelectionModelConfig(model_type="k4_itgpt"),
                run=config.SelectionRunConfig(),
            )
        )
    )

    orig_extract = musicality_audio.extract_audio_features_for_musicality
    with (
        musicality_audio.musicality_audio_cache_scope(cache_dir=tmp_path / "mcache"),
        mock.patch.object(
            musicality_audio,
            "extract_audio_features_for_musicality",
            wraps=orig_extract,
            autospec=True,
        ) as spy_extract,
    ):
        # Training-time aux path.
        ch_train = _make_chart(times, audio_path=str(wav_path))
        aux_train = aux_features.build_aux_features(ch_train, ds_cfg, mirror_mode=0)
        # Live generator decode path (shares active musicality_audio_cache_scope!).
        ch_live = selection_audio.build_selection_chart_for_onsets(
            times,
            audio_path=str(wav_path),
            bpm=120,
            beat_grid=None,
            difficulty="challenge",
            meter=12,
            target_density=2.0,
            song_audio=None,
        )
        aux_live = aux_features.build_aux_features(ch_live, ds_cfg, mirror_mode=0)
        # Extract called only ONCE across both train and live charts.
        assert spy_extract.call_count == 1

    c_sl = ds_cfg.chroma_contour_sim_slice
    assert c_sl is not None
    np.testing.assert_array_equal(
        aux_train[:, c_sl[0] : c_sl[1]], aux_live[:, c_sl[0] : c_sl[1]]
    )
    assert np.any(aux_train[:, c_sl[0] : c_sl[1]] != 0.0)

    # Disallow sibling chroma returns zeros cleanly (no warning on explicit opt-out).
    ch_dis = _make_chart(times, audio_path=str(wav_path), disallow_sibling_chroma=True)
    assert np.all(ch_dis.get_chroma_contour_sim_features() == 0.0)

    # Shared resolver checks (sr, hop_length) on active_cache and env disk cache dir.
    wrong_sr = musicality_audio.MusicalityAudioFeatures(
        chroma=np.ones((12, 50), dtype=np.float32),
        onset_z=np.zeros((50,), dtype=np.float32),
        rms_db=np.zeros((50,), dtype=np.float32),
        sr=16000,
        hop_length=256,
    )
    resolved_key = str(wav_path.resolve())
    with (
        musicality_audio.musicality_audio_cache_scope() as scoped,
        mock.patch.object(
            musicality_audio,
            "extract_audio_features_for_musicality",
            wraps=orig_extract,
            autospec=True,
        ) as spy_reextract,
    ):
        scoped[resolved_key] = wrong_sr
        live_ch = selection_audio._load_chroma_for_song(str(wav_path))
        assert live_ch is not None
        assert spy_reextract.call_count == 1
        assert scoped[resolved_key] is not None
        assert scoped[resolved_key].sr == 22050

    env_cache = tmp_path / "env_mcache"
    with mock.patch.dict(
        "os.environ", {"STEPCOVNET_MUSICALITY_AUDIO_CACHE_DIR": str(env_cache)}
    ):
        assert motif_local_sim.resolve_chroma_disk_cache_dir() == env_cache
        assert selection_audio._load_chroma_for_song(str(wav_path)) is not None
    assert (env_cache / "musicality_audio").is_dir()


def test_disk_cache_roundtrip_and_two_tier_base_derivation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "aux_cache"
    cache_dir.mkdir()
    monkeypatch.setenv("STEPCOVNET_AUX_CACHE_DIR", str(cache_dir))

    data_root = tmp_path / "corpus"
    song_dir = data_root / "pack" / "song_a"
    song_dir.mkdir(parents=True)
    audio_path = song_dir / "song_a.ogg"
    audio_path.write_bytes(b"fake-audio")

    # Minimal MERT sidecar so base-cache derivation path activates.
    mert = np.random.default_rng(1).normal(size=(300, 8)).astype(np.float32)
    np.save(song_dir / "song_a.muq.npy", mert)
    stems = np.random.default_rng(2).normal(size=(16, 48, 36)).astype(np.float32)
    np.save(song_dir / "song_a.stems48_44k.npy", stems)
    chroma, times = _make_chroma_from_pcs([0, 2, 4, 5, 7, 7, 9, 11])
    np.save(song_dir / "song_a.chroma.npy", chroma)

    def _loader() -> np.ndarray:
        return mert

    def _build_pair() -> list[chart_mod.SelectionChart]:
        out = []
        for diff in ("hard", "challenge"):
            ch = _make_chart(
                times,
                audio_path=str(audio_path),
                disallow_sibling_stems48=False,
                song_audio=mert,
            )
            ch.difficulty = diff
            ch._song_audio_loader = _loader
            out.append(ch)
        return out

    # Step 1: Build base cache WITH local_sim + drum_local_sim, WITHOUT chroma.
    ds_base = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(data_root),
        audio_feature_type="mert",
        mert_file_suffix=".muq.npy",
        audio_radius=2,
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=True,
        use_chroma_contour_sim_input=False,
    )
    charts_base = _build_pair()
    aux_features.precompute_selection_aux(charts_base, ds_base, num_workers=1)
    assert charts_base[0]._drum_local_sim_cache is not None
    assert charts_base[0]._chroma_contour_sim_cache is None

    # Step 2: Derive chroma_contour_sim from existing drum_local_sim cache.
    ds_chroma = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(data_root),
        audio_feature_type="mert",
        mert_file_suffix=".muq.npy",
        audio_radius=2,
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=True,
        use_chroma_contour_sim_input=True,
    )
    charts_der = _build_pair()
    orig_compute_csim = aux_features.motif_audio.compute_chroma_contour_sim_features
    with (
        mock.patch.object(
            aux_features.motif_audio,
            "compute_drum_local_sim_features",
            side_effect=AssertionError("should reuse drum_local_sim from base cache"),
            autospec=True,
        ),
        mock.patch.object(
            aux_features.motif_audio,
            "compute_chroma_contour_sim_features",
            wraps=orig_compute_csim,
            autospec=True,
        ) as spy_csim,
    ):
        aux_features.precompute_selection_aux(charts_der, ds_chroma, num_workers=1)
        assert spy_csim.call_count == 2  # once per chart; chroma loaded once per song

    expected = motif_local_sim.compute_chroma_contour_sim_features(chroma, times)
    assert charts_der[0]._chroma_contour_sim_cache is not None
    np.testing.assert_allclose(
        charts_der[0]._chroma_contour_sim_cache, expected, atol=1e-6
    )

    # Step 3: Warm cache HIT loads chroma_contour_sim directly from .core.npz.
    charts_hit = _build_pair()
    with mock.patch.object(
        aux_features.motif_audio,
        "compute_chroma_contour_sim_features",
        side_effect=AssertionError("should hit .core.npz cache"),
        autospec=True,
    ):
        aux_features.precompute_selection_aux(charts_hit, ds_chroma, num_workers=1)
    assert charts_hit[0]._chroma_contour_sim_cache is not None
    np.testing.assert_allclose(
        charts_hit[0]._chroma_contour_sim_cache, expected, atol=1e-6
    )

    # teacher_cache._clear_charts_aux_cache clears _chroma_contour_sim_cache.
    teacher_cache._clear_charts_aux_cache(charts_hit)
    assert charts_hit[0]._chroma_contour_sim_cache is None

    # Injecting in-memory chroma bypasses disk cache key aliasing.
    charts_mem = _build_pair()
    charts_mem[0].chroma = chroma
    assert aux_disk_cache.build_cache_key(charts_mem, ds_chroma, motif_k=1) is None

    # Presets capability tag includes chroma_contour_sim.
    assert "chroma_contour_sim" in presets.RUNTIME_PRESET_CAPABILITIES


def test_missing_chroma_fails_loud_and_extract_script_roundtrip(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    cache_dir = tmp_path / "aux_cache_miss"
    cache_dir.mkdir()
    monkeypatch.setenv("STEPCOVNET_AUX_CACHE_DIR", str(cache_dir))

    data_root = tmp_path / "corpus"
    song_dir = data_root / "pack" / "song_miss"
    song_dir.mkdir(parents=True)
    missing_audio = song_dir / "song_miss.ogg"
    times = np.linspace(0.1, 2.0, 8, dtype=np.float64)
    ch = _make_chart(times, audio_path=str(missing_audio))
    ds_chroma = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(data_root),
        audio_feature_type="none",
        use_chroma_contour_sim_input=True,
    )

    # No chroma or audio on disk -> build_cache_key returns None (even for audio_type='none').
    assert aux_disk_cache.build_cache_key([ch], ds_chroma, motif_k=1) is None

    # Direct chart getter warns loudly instead of silent zero-fill.
    with pytest.warns(RuntimeWarning, match="Missing chroma/audio"):
        z = ch.get_chroma_contour_sim_features()
    assert np.all(z == 0.0)

    # Training precompute fails loud and never writes poisoned .core.npz.
    ch_fail = _make_chart(times, audio_path=str(missing_audio))
    with pytest.raises(FileNotFoundError, match="missing chroma"):
        aux_features.precompute_selection_aux([ch_fail], ds_chroma, num_workers=1)
    assert list(cache_dir.glob("*.core.npz")) == []

    # Explicit opt-in override allows fallback with warning.
    monkeypatch.setenv("STEPCOVNET_ALLOW_MISSING_CHROMA", "1")
    ch_allow = _make_chart(times, audio_path=str(missing_audio))
    aux_features.precompute_selection_aux([ch_allow], ds_chroma, num_workers=1)
    assert ch_allow._chroma_contour_sim_cache is not None
    assert np.all(ch_allow._chroma_contour_sim_cache == 0.0)
    monkeypatch.delenv("STEPCOVNET_ALLOW_MISSING_CHROMA")

    # End-to-end check on scripts/extract_chroma_features.py -> float16 *.chroma.npy.
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / float(sr)
    wav_path = song_dir / "song_miss.wav"
    sf.write(str(wav_path), (0.4 * np.sin(2.0 * np.pi * 440.0 * t)), sr)
    spec = importlib.util.spec_from_file_location(
        "extract_chroma_features",
        pathlib.Path("scripts/extract_chroma_features.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--dir", str(song_dir), "--workers", "1"]) == 0
    sidecar = wav_path.with_suffix(".chroma.npy")
    assert sidecar.is_file()
    arr = np.load(sidecar)
    assert arr.dtype == np.float16
    assert arr.ndim == 2 and arr.shape[0] == 12
    # Second run skips existing sidecar cleanly.
    assert mod.main(["--dir", str(song_dir), "--workers", "1"]) == 0

    # Cache key updates when chroma_sr / chroma_hop_length changes.
    ch_wav_a = _make_chart(times, audio_path=str(wav_path))
    ch_wav_b = _make_chart(times, audio_path=str(wav_path))
    ch_wav_b.chroma_sr = 16000
    assert aux_disk_cache.build_cache_key(
        [ch_wav_a], ds_chroma, motif_k=1
    ) != aux_disk_cache.build_cache_key([ch_wav_b], ds_chroma, motif_k=1)


def test_tpu_kd_config_validates_and_matches_schema() -> None:
    cfg_path = pathlib.Path(
        "configs/stage2/k4_itgpt_muq_512d12l_cross4_hdur_drum_chroma_sim_clean_kd_multigenre_tpu.json"
    )
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    exp = config.SelectionExperimentConfig.from_dict(raw)
    assert exp.dataset.use_chroma_contour_sim_input is True
    assert exp.dataset.use_drum_local_sim_input is True
    assert exp.dataset.use_local_audio_sim_input is True
    assert exp.dataset.tempo_octave_aug_prob == 0.0
    assert exp.run.kd_kl_weight > 0.0
    assert exp.model.model_type == constants.MODEL_TYPE_K4_ITGPT
