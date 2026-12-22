from __future__ import annotations

import pathlib
import types

import numpy as np
import pytest

from stepcovnet.stage2 import kind_planner_features as kpf


def test_kind_planner_features_resolvers_edges_and_pool_roundtrip(
    tmp_path: pathlib.Path,
) -> None:
    # Resolvers: direct, glob fallback, and missing.
    audio = tmp_path / "song.ogg"
    audio.write_bytes(b"")
    assert kpf.resolve_stems48_44k_path(audio) is None
    assert kpf.resolve_muq_path(audio) is None

    alt_stems = tmp_path / "alt.stems48_44k.npy"
    np.save(alt_stems, np.zeros((2, 48, 36), dtype=np.float16))
    assert kpf.resolve_stems48_44k_path(audio) == alt_stems
    direct_stems = tmp_path / "song.stems48_44k.npy"
    np.save(direct_stems, np.zeros((2, 48, 36), dtype=np.float16))
    assert kpf.resolve_stems48_44k_path(audio) == direct_stems

    alt_muq = tmp_path / "alt.muq.npy"
    np.save(alt_muq, np.zeros((100, kpf.MUQ_DIM), dtype=np.float16))
    assert kpf.resolve_muq_path(audio) == alt_muq
    direct_muq = tmp_path / "song.muq.npy"
    np.save(direct_muq, np.zeros((100, kpf.MUQ_DIM), dtype=np.float16))
    assert kpf.resolve_muq_path(audio) == direct_muq

    # Non-existent parent returns None cleanly.
    missing = tmp_path / "nope" / "song.ogg"
    assert kpf.resolve_stems48_44k_path(missing) is None
    assert kpf.resolve_muq_path(missing) is None

    # Empty & single-step edge cases.
    assert kpf.extract_rhythm_features(
        np.zeros(0), np.zeros(0), difficulty="hard", meter=8, bpm=120, density=1
    ).shape == (0, kpf.RHYTHM_BASE_DIM)
    assert kpf.extract_rhythm_features(
        np.array([0.0]), np.array([0.0]), difficulty="hard", meter=8, bpm=120, density=1
    ).shape == (1, kpf.RHYTHM_BASE_DIM)

    muq = np.random.default_rng(0).standard_normal((100, 16)).astype(np.float16)
    assert kpf.extract_muq_sustain_scalars(muq, np.zeros(0)).shape == (
        0,
        kpf.MUQ_SUSTAIN_SCALAR_DIM,
    )
    assert kpf.extract_muq_sustain_scalars(muq, np.array([0.5])).shape == (
        1,
        kpf.MUQ_SUSTAIN_SCALAR_DIM,
    )
    assert kpf.extract_muq_unique_frames(muq, np.zeros(0, dtype=np.int64)).shape == (
        0,
        32,
    )

    with pytest.raises(ValueError, match="Expected stems48 shape"):
        kpf.extract_stems48_step_features(np.zeros((2, 3)), np.array([0.0]))
    assert kpf.extract_stems48_step_features(
        np.zeros((0, 48, 36), dtype=np.float16), np.array([0.0])
    ).shape == (1, kpf.STEMS_POOLED_DIM)
    assert kpf.extract_stems48_step_features(
        np.zeros((2, 48, 36), dtype=np.float16), np.array([0.5])
    ).shape == (1, kpf.STEMS_POOLED_DIM)
    assert kpf.extract_note_kind_targets(
        np.array([1], dtype=np.int64), np.zeros((1, 4), dtype=np.float32)
    )[1].tolist() == [0]

    # build_or_load_chart_pool build + cache HIT + missing .muq.npy error.
    no_stems_dir = tmp_path / "nostems"
    no_stems_dir.mkdir()
    audio_ns = no_stems_dir / "ns.ogg"
    audio_ns.write_bytes(b"")
    np.save(
        no_stems_dir / "ns.muq.npy",
        np.zeros((100, kpf.MUQ_DIM), dtype=np.float16),
    )

    charts = [
        types.SimpleNamespace(
            audio_path=str(audio),
            difficulty="hard",
            meter=8,
            bpm=120.0,
            density=2.0,
            n_steps=3,
            beats=np.array([0.0, 0.5, 1.0], dtype=np.float64),
            times_sec=np.array([0.0, 0.25, 0.5], dtype=np.float64),
            arrow_codes=np.array([1, 4, 16], dtype=np.int64),
            hold_states=np.zeros((3, 4), dtype=np.float32),
        ),
        types.SimpleNamespace(
            audio_path=str(audio_ns),
            difficulty="easy",
            meter=4,
            bpm=120.0,
            density=1.0,
            n_steps=2,
            beats=np.array([0.0, 0.5], dtype=np.float64),
            times_sec=np.array([0.0, 0.25], dtype=np.float64),
            arrow_codes=np.array([1, 1], dtype=np.int64),
            hold_states=np.zeros((2, 4), dtype=np.float32),
        ),
    ]
    pool = kpf.build_or_load_chart_pool(
        charts, cache_root=tmp_path / "pool", split_tag="train"
    )
    assert len(pool) == 2
    assert pool.rhythm.shape == (5, kpf.RHYTHM_FEATURE_DIM)
    assert pool.muq_unique.shape[1] == kpf.MUQ_POOLED_DIM
    assert pool.stems.shape == (5, kpf.STEMS_POOLED_DIM)
    # Second call hits cached DONE marker.
    pool2 = kpf.build_or_load_chart_pool(
        charts, cache_root=tmp_path / "pool", split_tag="train"
    )
    assert len(pool2) == 2

    # Missing .muq.npy raises FileNotFoundError during pool build.
    bad_charts = [
        types.SimpleNamespace(
            audio_path=str(missing),
            difficulty="hard",
            meter=8,
            bpm=120.0,
            density=1.0,
            n_steps=1,
            beats=np.array([0.0], dtype=np.float64),
            times_sec=np.array([0.0], dtype=np.float64),
            arrow_codes=np.array([1], dtype=np.int64),
            hold_states=np.zeros((1, 4), dtype=np.float32),
        )
    ]
    with pytest.raises(FileNotFoundError, match="Missing .muq.npy"):
        kpf.build_or_load_chart_pool(
            bad_charts, cache_root=tmp_path / "pool_bad", split_tag="val"
        )
