from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import pytest
import torch

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.e2e_eval import eval_cli_helpers, stage1_cache
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import slots as ddcl_slots
from stepcovnet.slot48 import stems48 as stems48_mod
from stepcovnet.slot48 import structure as ddcl_structure
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import audio_cache, decoding, ensemble, loaders
from stepcovnet.stage1.models.families import conformer_families


def _make_grid(
    n_beats: int = 16,
    *,
    bpm: float = 120.0,
    first_beat: float = 0.0,
    first_downbeat_idx: int = 0,
) -> beat_grid_mod.BeatGrid:
    ibi = 60.0 / bpm
    beat_times = first_beat + np.arange(n_beats, dtype=np.float64) * ibi
    db_times = beat_times[first_downbeat_idx::4]
    return beat_grid_mod.BeatGrid(
        beat_times=beat_times,
        downbeat_times=db_times,
        bpm=bpm,
        tracker="test",
    )


def _make_synth_song_arrays(
    n_beats: int = 16,
    *,
    bpm: float = 120.0,
    muq_dim: int = 8,
    stems_dim: int = 36,
) -> tuple[beat_grid_mod.BeatGrid, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    grid = _make_grid(n_beats, bpm=bpm)
    total_sec = float(grid.beat_times_with_end[-1]) + 0.5
    n_muq_frames = int(np.ceil(total_sec * ddcl_structure.STRUCT_MUQ_FPS))
    muq_100hz = rng.standard_normal((n_muq_frames, muq_dim)).astype(np.float32)
    stems_beat = np.abs(
        rng.standard_normal((n_beats, 48, stems_dim)).astype(np.float32)
    )
    return grid, muq_100hz, stems_beat


def _build_tiny_conformer(
    *,
    use_struct_bar: bool,
    feature_dim: int = 8,
    n_frames_per_beat: int = 48,
    nonzero_struct_proj: bool = False,
) -> conformer_families.Stage1Conformer:
    torch.manual_seed(13)
    model = conformer_families.Stage1Conformer(
        d_model=16,
        n_heads=2,
        n_layers=2,
        cnn_hidden=8,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        cond_dim=8,
        d_skip=8,
        audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat=n_frames_per_beat,
        feature_dim=feature_dim,
        use_audio_context=False,
        use_subbeat_skip=True,
        use_struct_bar=use_struct_bar,
    )
    if use_struct_bar and nonzero_struct_proj and model.struct_bar_proj is not None:
        with torch.no_grad():
            model.struct_bar_proj.weight.fill_(0.35)
            model.struct_bar_proj.bias.fill_(0.05)
    model.eval()
    return model


def _save_synth_song_sidecars(
    tmp_path: pathlib.Path,
    grid: beat_grid_mod.BeatGrid,
    muq_100hz: np.ndarray,
    stems_beat: np.ndarray,
    *,
    write_struct_sidecar: bool = True,
    write_stems_sidecar: bool = True,
) -> pathlib.Path:
    audio_path = tmp_path / "synth_song.wav"
    audio_path.write_bytes(b"RIFF")
    np.save(audio_path.with_suffix(".muq.npy"), muq_100hz.astype(np.float16))
    if write_stems_sidecar:
        np.save(
            audio_path.with_suffix(".stems48_44k.npy"), stems_beat.astype(np.float16)
        )
    if write_struct_sidecar:
        seg = prep_models.BpmSegment(start_beat=0.0, bpm=float(grid.bpm))
        bt_slots = ddcl_slots.beat_times_sec(grid.n_beats, 0.0, [seg])
        # Match extract_struct_bar_features.py sidecar generation path.
        sb = ddcl_structure.extract_song_struct_bar_sidecar(audio_path, bt_slots)
        np.save(audio_path.with_suffix(".struct_bar.npy"), sb)
    return audio_path


def test_needs_struct_bar_probes_single_wrapped_and_ensemble() -> None:
    m_off = _build_tiny_conformer(use_struct_bar=False)
    m_on = _build_tiny_conformer(use_struct_bar=True)

    assert audio_cache.single_needs_struct_bar(m_off) is False
    assert audio_cache.single_needs_struct_bar(m_on) is True
    assert audio_cache.needs_struct_bar(m_off) is False
    assert audio_cache.needs_struct_bar(m_on) is True

    class _CompiledWrap:
        def __init__(self, inner: Any) -> None:
            self._orig_mod = inner

    assert audio_cache.single_needs_struct_bar(_CompiledWrap(m_on)) is True
    assert audio_cache.single_needs_struct_bar(_CompiledWrap(m_off)) is False

    ens_off = loaders.OnsetEnsembleModelWrapper(
        models=(m_off, m_off), weights=(0.5, 0.5)
    )
    ens_mix = loaders.OnsetEnsembleModelWrapper(
        models=(m_off, m_on), weights=(0.5, 0.5)
    )
    assert audio_cache.needs_struct_bar(ens_off) is False
    assert audio_cache.needs_struct_bar(ens_mix) is True


def test_sidecar_load_and_onthefly_compute_exact_parity(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid, muq_100hz, stems_beat = _make_synth_song_arrays(n_beats=16, bpm=120.0)
    audio_path = _save_synth_song_sidecars(
        tmp_path, grid, muq_100hz, stems_beat, write_struct_sidecar=True
    )
    m_on = _build_tiny_conformer(use_struct_bar=True)

    sb_sidecar = audio_cache.extract_optional_struct_bar(
        str(audio_path),
        grid,
        m_on,
        device="cpu",
        use_mert_cache=True,
        target_n_beats=grid.n_beats,
    )
    assert sb_sidecar is not None
    assert sb_sidecar.shape == (16, ddcl_structure.STRUCT_BAR_DIM)
    assert sb_sidecar.dtype == np.float16

    # On-the-fly with cached fp16 sibling arrays passed/loaded must match sidecar bit-for-bit.
    muq_fp16 = np.load(audio_path.with_suffix(".muq.npy"))
    stems_fp16 = np.load(audio_path.with_suffix(".stems48_44k.npy"))
    with audio_cache.song_phase1_cache_scope():
        p1 = audio_cache.get_active_phase1_audio_cache()
        assert p1 is not None
        p1["raw_ssl"][(str(audio_path), ".muq.npy")] = muq_fp16
        sb_onthefly_reused = audio_cache.extract_optional_struct_bar(
            str(audio_path),
            grid,
            m_on,
            device="cpu",
            use_mert_cache=False,
            target_n_beats=grid.n_beats,
            beat_stems48_44k=stems_fp16,
        )
    assert sb_onthefly_reused is not None
    assert sb_onthefly_reused.shape == sb_sidecar.shape
    np.testing.assert_array_equal(sb_onthefly_reused, sb_sidecar)

    # Also verify raw OOD path with no sidecars falls back to MuQ + stems48 extraction.
    ood_audio = tmp_path / "ood_song.wav"
    ood_audio.write_bytes(b"RIFF")
    calls = {"muq": 0, "stems": 0}

    def _fake_load_muq(
        _path: str,
        *,
        mert_layers: tuple[int, ...],
        mert_cache_suffix: str,
        device: str,
        use_mert_cache: bool,
    ) -> np.ndarray:
        del mert_layers, device
        assert mert_cache_suffix == ".muq.npy"
        assert use_mert_cache is False
        calls["muq"] += 1
        return muq_fp16

    def _fake_stems(_path: str, beat_times: np.ndarray, **_kw: Any) -> np.ndarray:
        assert beat_times.size == grid.n_beats + 1
        calls["stems"] += 1
        return stems_fp16

    monkeypatch.setattr(
        stage1_inference, "load_or_extract_mert_for_audio", _fake_load_muq
    )
    monkeypatch.setattr(
        stems48_mod, "compute_beat_synced_stems48_44k_features", _fake_stems
    )
    sb_ood = audio_cache.extract_optional_struct_bar(
        str(ood_audio),
        grid,
        m_on,
        device="cpu",
        use_mert_cache=False,
        target_n_beats=grid.n_beats,
    )
    assert calls == {"muq": 1, "stems": 1}
    assert sb_ood is not None
    np.testing.assert_array_equal(sb_ood, sb_sidecar)

    # Non-struct_bar model returns None immediately without invoking extractors.
    m_off = _build_tiny_conformer(use_struct_bar=False)
    assert (
        audio_cache.extract_optional_struct_bar(
            str(ood_audio), grid, m_off, device="cpu", use_mert_cache=False
        )
        is None
    )
    assert calls == {"muq": 1, "stems": 1}


def test_predict_pack_and_onsets_sidecar_vs_onthefly_parity(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid, muq_100hz, stems_beat = _make_synth_song_arrays(n_beats=12, bpm=120.0)
    audio_path = _save_synth_song_sidecars(
        tmp_path, grid, muq_100hz, stems_beat, write_struct_sidecar=True
    )
    m_on = _build_tiny_conformer(use_struct_bar=True, nonzero_struct_proj=True)
    m_on.mert_cache_suffix = ".muq.npy"

    stems_fp16 = np.load(audio_path.with_suffix(".stems48_44k.npy"))
    stems_calls = {"count": 0}

    def _fake_stems(_path: str, _bt: np.ndarray, **_kw: Any) -> np.ndarray:
        stems_calls["count"] += 1
        return stems_fp16

    monkeypatch.setattr(
        stems48_mod, "compute_beat_synced_stems48_44k_features", _fake_stems
    )

    presets = (
        loaders.DifficultyPreset(name="Medium", meter=6, target_density=1.0),
        loaders.DifficultyPreset(name="Hard", meter=9, target_density=2.0),
    )
    slot_grids_cache: dict[str, np.ndarray] = {}
    stage1_inference.predict_itgpt_pack_from_audio(
        str(audio_path),
        m_on,
        difficulties=presets,
        beat_grid=grid,
        use_mert_cache=True,
        device="cpu",
        filter_silence=False,
        out_slot_prob_grids=slot_grids_cache,
        use_audio_density_prior=False,
    )
    assert stems_calls["count"] == 0

    slot_grids_fly: dict[str, np.ndarray] = {}
    stage1_inference.predict_itgpt_pack_from_audio(
        str(audio_path),
        m_on,
        difficulties=presets,
        beat_grid=grid,
        use_mert_cache=False,
        device="cpu",
        filter_silence=False,
        out_slot_prob_grids=slot_grids_fly,
        use_audio_density_prior=False,
    )
    assert stems_calls["count"] == 1
    for preset in presets:
        np.testing.assert_allclose(
            slot_grids_fly[preset.name], slot_grids_cache[preset.name], atol=1e-6
        )

    # Confirm single-difficulty onset entrypoint matches as well.
    sp_cache: dict[str, np.ndarray] = {}
    sp_fly: dict[str, np.ndarray] = {}
    t_cache, _ = stage1_inference.predict_itgpt_onsets_from_audio(
        str(audio_path),
        m_on,
        beat_grid=grid,
        use_mert_cache=True,
        device="cpu",
        filter_silence=False,
        out_slot_probs=sp_cache,
        threshold=0.1,
    )
    t_fly, _ = stage1_inference.predict_itgpt_onsets_from_audio(
        str(audio_path),
        m_on,
        beat_grid=grid,
        use_mert_cache=False,
        device="cpu",
        filter_silence=False,
        out_slot_probs=sp_fly,
        threshold=0.1,
    )
    np.testing.assert_array_equal(t_fly, t_cache)
    np.testing.assert_allclose(sp_fly["slot_probs"], sp_cache["slot_probs"], atol=1e-6)

    # Zeroed struct_bar sidecar changes predictions measurably when proj weights != 0.
    zero_audio = tmp_path / "zero_sb.wav"
    zero_audio.write_bytes(b"RIFF")
    np.save(
        zero_audio.with_suffix(".muq.npy"),
        np.load(audio_path.with_suffix(".muq.npy")),
    )
    np.save(
        zero_audio.with_suffix(".struct_bar.npy"),
        np.zeros((grid.n_beats, ddcl_structure.STRUCT_BAR_DIM), dtype=np.float16),
    )
    slot_grids_zero: dict[str, np.ndarray] = {}
    stage1_inference.predict_itgpt_pack_from_audio(
        str(zero_audio),
        m_on,
        difficulties=presets,
        beat_grid=grid,
        use_mert_cache=True,
        device="cpu",
        filter_silence=False,
        out_slot_prob_grids=slot_grids_zero,
        use_audio_density_prior=False,
    )
    assert not np.allclose(
        slot_grids_zero["Medium"], slot_grids_cache["Medium"], atol=1e-5
    )


def test_mixed_ensemble_passes_struct_bar_only_to_enabled_member(
    tmp_path: pathlib.Path,
) -> None:
    grid, muq_100hz, stems_beat = _make_synth_song_arrays(n_beats=12, bpm=120.0)
    audio_path = _save_synth_song_sidecars(
        tmp_path, grid, muq_100hz, stems_beat, write_struct_sidecar=True
    )
    m_off = _build_tiny_conformer(use_struct_bar=False)
    m_on = _build_tiny_conformer(use_struct_bar=True, nonzero_struct_proj=True)
    m_off.mert_cache_suffix = ".muq.npy"
    m_on.mert_cache_suffix = ".muq.npy"

    seen_keys: dict[str, list[tuple[bool, tuple[int, ...] | None]]] = {
        "off": [],
        "on": [],
    }
    orig_off_enc = m_off.encode_audio_prefix
    orig_on_enc = m_on.encode_audio_prefix

    def _spy_off(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
        sb = inputs.get("struct_bar")
        seen_keys["off"].append(
            (sb is not None, tuple(sb.shape) if sb is not None else None)
        )
        return orig_off_enc(inputs)

    def _spy_on(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
        sb = inputs.get("struct_bar")
        seen_keys["on"].append(
            (sb is not None, tuple(sb.shape) if sb is not None else None)
        )
        return orig_on_enc(inputs)

    m_off.encode_audio_prefix = _spy_off  # type: ignore[method-assign]
    m_on.encode_audio_prefix = _spy_on  # type: ignore[method-assign]

    presets = (loaders.DifficultyPreset(name="Hard", meter=9, target_density=1.5),)
    standalone_off: dict[str, np.ndarray] = {}
    stage1_inference.predict_itgpt_pack_from_audio(
        str(audio_path),
        m_off,
        difficulties=presets,
        beat_grid=grid,
        use_mert_cache=True,
        device="cpu",
        filter_silence=False,
        out_slot_prob_grids=standalone_off,
        use_audio_density_prior=False,
    )
    standalone_on: dict[str, np.ndarray] = {}
    stage1_inference.predict_itgpt_pack_from_audio(
        str(audio_path),
        m_on,
        difficulties=presets,
        beat_grid=grid,
        use_mert_cache=True,
        device="cpu",
        filter_silence=False,
        out_slot_prob_grids=standalone_on,
        use_audio_density_prior=False,
    )

    seen_keys["off"].clear()
    seen_keys["on"].clear()
    ens = loaders.OnsetEnsembleModelWrapper(models=(m_off, m_on), weights=(0.4, 0.6))
    ens_grids: dict[str, np.ndarray] = {}
    stage1_inference.predict_itgpt_pack_from_audio(
        str(audio_path),
        ens,
        difficulties=presets,
        beat_grid=grid,
        use_mert_cache=True,
        device="cpu",
        filter_silence=False,
        out_slot_prob_grids=ens_grids,
        use_audio_density_prior=False,
    )
    assert seen_keys["off"] == [(False, None)]
    assert len(seen_keys["on"]) == 1
    has_sb, sb_shape = seen_keys["on"][0]
    assert has_sb is True
    assert sb_shape is not None and sb_shape[0] == 1 and sb_shape[2] == 14
    expected = 0.4 * standalone_off["Hard"] + 0.6 * standalone_on["Hard"]
    np.testing.assert_allclose(ens_grids["Hard"], expected, atol=1e-6)


def test_bar_phase_tta_shift_tta_and_downbeat_trim_pad_struct_bar() -> None:
    n_beats = 10
    sb = (
        np.arange(n_beats * ddcl_structure.STRUCT_BAR_DIM, dtype=np.float32).reshape(
            n_beats, ddcl_structure.STRUCT_BAR_DIM
        )
        + 1.0
    )
    mert = np.ones((n_beats, 48, 8), dtype=np.float32)
    stream = np.full((n_beats, 2), 120.0, dtype=np.float32)
    slots = np.zeros((n_beats, 48), dtype=np.float32)
    charts = decoding.build_tta_charts(
        song_key="s",
        preset_specs=[("Hard", 9, stream, slots)],
        member_mert=mert,
        member_transient=None,
        member_beat_act=None,
        member_struct_bar=sb,
        phases=(0, 1, 2, 3),
        deltas=(-1, 0, 1),
        tr_shift=1,
    )
    assert len(charts) == 12
    for idx, ch in enumerate(charts):
        k = idx // 3
        assert ch.struct_bar is not None
        assert ch.struct_bar.shape == (n_beats + k, ddcl_structure.STRUCT_BAR_DIM)
        if k > 0:
            assert np.all(ch.struct_bar[:k] == 0.0)
        np.testing.assert_array_equal(ch.struct_bar[k:], sb)

    # Confirm max_beats truncation & downbeat trim/pad via predict_member_presets.
    m_on = _build_tiny_conformer(use_struct_bar=True, nonzero_struct_proj=True)
    probs, _, _, _ = ensemble.predict_member_presets(
        m_on,
        song_key="s",
        preset_specs=[("Hard", 9, stream, slots)],
        member_mert=mert,
        member_transient=None,
        member_struct_bar=sb,
        max_beats=8,
        device=torch.device("cpu"),
        amp_dtype=None,
        out_hold_probs=None,
        scale=0.0,
        s1_shift_tta=True,
        s1_bar_phase_tta=True,
        blend_w=0.0,
        hmm_alpha=0.0,
        beat_hmm_params=None,
        use_pack_batch_for_module=True,
    )
    assert len(probs) == 1
    assert probs[0].shape == (8, 48)

    # Test downbeat trim_start=2 and left_pad=3 in predict_itgpt_onsets_for_mert.
    for db_idx in (2, 5):
        grid = _make_grid(n_beats=12, bpm=120.0, first_downbeat_idx=db_idx)
        mert_12 = np.ones((12, 48, 8), dtype=np.float32)
        sb_12 = np.arange(12 * 14, dtype=np.float32).reshape(12, 14) / 100.0
        out_sp: dict[str, np.ndarray] = {}
        stage1_inference.predict_itgpt_onsets_for_mert(
            "s",
            mert_12,
            grid,
            m_on,
            difficulty="Hard",
            target_density=1.5,
            meter=9,
            threshold=0.5,
            max_beats=16,
            device=torch.device("cpu"),
            align_downbeat=True,
            beat_struct_bar=sb_12,
            out_slot_probs=out_sp,
        )
        assert "slot_probs" in out_sp


def test_stage1_cache_fingerprint_isolates_struct_bar(tmp_path: pathlib.Path) -> None:
    base_fp = stage1_cache.extend_onset_fingerprint("abc123", use_struct_bar=False)
    assert base_fp == "abc123"
    sb_fp = stage1_cache.extend_onset_fingerprint("abc123", use_struct_bar=True)
    assert sb_fp != base_fp

    run_dir_off = tmp_path / "run_off"
    run_dir_on = tmp_path / "run_on"
    run_dir_off.mkdir()
    run_dir_on.mkdir()
    ckpt_off = run_dir_off / "best.pt"
    ckpt_on = run_dir_on / "best.pt"
    ckpt_off.write_bytes(b"weights")
    ckpt_on.write_bytes(b"weights")
    (run_dir_off / "config.json").write_text(
        json.dumps({"model": {"use_struct_bar": False}}), encoding="utf-8"
    )
    (run_dir_on / "config.json").write_text(
        json.dumps({"model": {"use_struct_bar": True}}), encoding="utf-8"
    )
    fp_off = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(ckpt_off)],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="beat_this",
        snap_beats=False,
    )
    fp_on = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(ckpt_on)],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="beat_this",
        snap_beats=False,
    )
    assert fp_off != fp_on
