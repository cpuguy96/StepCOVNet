from __future__ import annotations

import os
import pathlib
import zlib
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.core import disk_cache
from stepcovnet.stage1 import constants as itgpt_constants
from stepcovnet.stage1.inference import loaders, member_cache, member_cache_io


def _make_grid(
    n_beats: int = 8, bpm: float = 120.0, tracker: str = "oracle"
) -> beat_tracking.BeatGrid:
    beat_times = np.arange(n_beats, dtype=np.float64) * (60.0 / bpm)
    return beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=beat_times[::4],
        bpm=bpm,
        tracker=tracker,
    )


def _make_dummy_hmm_params() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    patterns = np.zeros((2, itgpt_constants.N_SLOTS), dtype=np.float32)
    patterns[1, 0] = 1.0
    log_uni = np.log(np.array([0.6, 0.4], dtype=np.float64))
    log_trans = np.log(np.array([[0.7, 0.3], [0.4, 0.6]], dtype=np.float64))
    return patterns, log_uni, log_trans


def test_member_cache_scope_and_checkpoint_resolution(tmp_path: pathlib.Path) -> None:
    assert member_cache.get_active_member_cache() is None
    assert member_cache.get_active_member_cache_dir() is None

    with member_cache.member_cache_scope(None) as disabled:
        assert disabled is None
        assert member_cache.get_active_member_cache() is None

    cache_dir = tmp_path / "s1_members"
    with member_cache.member_cache_scope(cache_dir) as scope:
        assert scope is not None
        assert member_cache.get_active_member_cache() is scope
        assert member_cache.get_active_member_cache_dir() == cache_dir
    assert member_cache.get_active_member_cache() is None

    ckpt_a = tmp_path / "a.pt"
    ckpt_a.write_bytes(b"a")
    missing = tmp_path / "missing.pt"

    class _DummyModel:
        def __init__(self, checkpoint_path: str | None = None) -> None:
            if checkpoint_path is not None:
                self.checkpoint_path = checkpoint_path

    m0 = _DummyModel()
    m1 = _DummyModel(str(ckpt_a))
    m2 = _DummyModel(str(missing))
    ens = loaders.OnsetEnsembleModelWrapper(
        models=(m0, m1, m2),
        weights=(0.4, 0.4, 0.2),
        checkpoint_paths=(str(ckpt_a), "", str(missing)),
    )
    assert member_cache.resolve_member_checkpoint_path(ens, m0, 0) == ckpt_a
    assert member_cache.resolve_member_checkpoint_path(ens, m1, 1) == ckpt_a
    assert member_cache.resolve_member_checkpoint_path(ens, m2, 2) is None
    assert member_cache.resolve_member_checkpoint_path(m0, m0, 0) is None
    assert member_cache.resolve_member_checkpoint_path(m1, m1, 0) == ckpt_a


def test_build_key_roundtrip_upgrade_corrupt_and_pruning(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"weights-v1")
    audio = tmp_path / "song.ogg"
    audio.write_bytes(b"audio-v1")
    grid = _make_grid(6)
    bpm_arr = grid.per_beat_bpm()
    hmm = _make_dummy_hmm_params()

    base_kw: dict[str, Any] = {
        "checkpoint_path": ckpt,
        "audio_path": str(audio),
        "adj_beat_times_with_end": grid.beat_times_with_end,
        "per_beat_bpm": bpm_arr,
        "orig_n_beats": 6,
        "n_beats": 6,
        "preset_sig": ((10, 12),),
        "max_beats": 32,
        "amp_dtype": None,
        "s1_shift_tta": False,
        "s1_bar_phase_tta": False,
        "eff_blend_w": 0.0,
        "eff_hmm_alpha": 0.0,
        "eff_card_w": 0.0,
        "eff_hmm_params": None,
        "mert_layers": (2, 6, 10, 16),
        "mert_cache_suffix": ".mert.npy",
        "grid_tracker": "oracle",
        "use_mert_cache": True,
    }
    key_a = member_cache.build_member_pack_cache_key(**base_kw)
    assert key_a == member_cache.build_member_pack_cache_key(**base_kw)
    assert key_a != member_cache.build_member_pack_cache_key(
        **{**base_kw, "audio_path": "virtual_song.ogg"}
    )
    assert key_a != member_cache.build_member_pack_cache_key(
        **{**base_kw, "eff_hmm_alpha": 0.1, "eff_hmm_params": hmm}
    )
    assert key_a != member_cache.build_member_pack_cache_key(
        **{**base_kw, "eff_hmm_alpha": 0.1, "eff_hmm_params": None}
    )
    assert key_a != member_cache.build_member_pack_cache_key(
        **{**base_kw, "amp_dtype": torch.float16}
    )
    assert member_cache.build_member_pack_cache_key(
        **{**base_kw, "amp_dtype": torch.float16}
    ) != member_cache.build_member_pack_cache_key(
        **{**base_kw, "amp_dtype": torch.bfloat16}
    )

    cache_dir = tmp_path / "cache"
    assert member_cache_io.load_member_pack_cache(cache_dir, key_a, n_presets=1) is None

    rng = np.random.default_rng(123)
    probs = [rng.uniform(0.499, 0.501, size=(6, 48)).astype(np.float32)]
    hs = [rng.uniform(0.0, 1.0, size=(6, 48)).astype(np.float32)]
    he = [rng.uniform(0.0, 1.0, size=(6, 48)).astype(np.float32)]
    off = [rng.uniform(-0.5, 0.5, size=(6, 48)).astype(np.float32)]
    jump = [rng.uniform(0.0, 1.0, size=(6, 48)).astype(np.float32)]
    card = [rng.normal(size=(6, 5)).astype(np.float32)]
    trans = [rng.uniform(0.0, 1.0, size=(6,)).astype(np.float32)]
    audio_nz = np.array([False, True, True, True, True, True], dtype=bool)

    pack_hold = member_cache_io.CachedMemberPack(
        probs=probs,
        hs=hs,
        he=he,
        audio_nz=audio_nz,
        saved_want_hold=True,
    )
    saved_path = member_cache_io.save_member_pack_cache(cache_dir, key_a, pack_hold)
    assert saved_path.is_file()

    loaded = member_cache_io.load_member_pack_cache(cache_dir, key_a, n_presets=1)
    assert loaded is not None
    assert np.array_equal(loaded.probs[0], probs[0])
    assert loaded.hs is not None and np.array_equal(loaded.hs[0], hs[0])
    assert loaded.he is not None and np.array_equal(loaded.he[0], he[0])
    assert loaded.off is None and loaded.jump is None
    assert loaded.audio_nz is not None and np.array_equal(loaded.audio_nz, audio_nz)
    assert loaded.satisfies(
        want_hold=True,
        want_subslot=False,
        want_card=False,
        want_trans=False,
        want_jump=False,
        need_audio_nz=True,
    )
    assert not loaded.satisfies(
        want_hold=True,
        want_subslot=False,
        want_card=False,
        want_trans=False,
        want_jump=True,
    )

    pack_upgrade = member_cache_io.CachedMemberPack(
        probs=probs,
        off=off,
        card=card,
        trans=trans,
        jump=jump,
        saved_want_subslot=True,
        saved_want_card=True,
        saved_want_trans=True,
        saved_want_jump=True,
    )
    member_cache_io.save_member_pack_cache(
        cache_dir, key_a, pack_upgrade, existing=loaded
    )
    upgraded = member_cache_io.load_member_pack_cache(cache_dir, key_a, n_presets=1)
    assert upgraded is not None
    assert upgraded.satisfies(
        want_hold=True,
        want_subslot=True,
        want_card=True,
        want_trans=True,
        want_jump=True,
        need_audio_nz=True,
    )
    assert upgraded.hs is not None and np.array_equal(upgraded.hs[0], hs[0])
    assert upgraded.off is not None and np.array_equal(upgraded.off[0], off[0])
    assert upgraded.card is not None and np.array_equal(upgraded.card[0], card[0])
    assert upgraded.trans is not None and np.array_equal(upgraded.trans[0], trans[0])
    assert upgraded.jump is not None and np.array_equal(upgraded.jump[0], jump[0])
    assert upgraded.audio_nz is not None and np.array_equal(upgraded.audio_nz, audio_nz)

    assert member_cache_io.load_member_pack_cache(cache_dir, key_a, n_presets=2) is None
    assert not saved_path.exists()

    saved_path.write_bytes(b"not-a-valid-npz")
    assert member_cache_io.load_member_pack_cache(cache_dir, key_a, n_presets=1) is None
    assert not saved_path.exists()

    saved_path.write_bytes(b"zlib-corrupt")
    with mock.patch.object(
        np, "load", side_effect=zlib.error("bad deflate stream"), autospec=True
    ):
        assert (
            member_cache_io.load_member_pack_cache(cache_dir, key_a, n_presets=1)
            is None
        )
    assert not saved_path.exists()

    disk_cache.reset_dir_size_tracker()
    stale = cache_dir / "stale.npz"
    stale.write_bytes(b"x" * 4096)
    old_ts = 1000.0
    os.utime(stale, (old_ts, old_ts))
    monkeypatch.setenv(disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR, "0.00000001")
    member_cache_io.save_member_pack_cache(
        cache_dir,
        key_a,
        member_cache_io.CachedMemberPack(probs=probs),
        existing=member_cache_io.CachedMemberPack(probs=[probs[0], probs[0]]),
    )
    assert not stale.exists()

    with (
        mock.patch.object(
            np,
            "savez_compressed",
            side_effect=OSError("disk full"),
            autospec=True,
        ),
        pytest.raises(OSError, match="disk full"),
    ):
        member_cache_io.save_member_pack_cache(
            cache_dir, "fail_key", member_cache_io.CachedMemberPack(probs=probs)
        )
    assert not list(cache_dir.glob(".fail_key.*.tmp.npz"))

    assert member_cache_io.compute_audio_nonzero_mask(np.empty((0, 4, 8))).size == 0

    # Corrupt probs rank (1-D) and audio_nz length mismatch are unlinked as misses.
    bad_rank = cache_dir / "bad_rank.npz"
    np.savez_compressed(
        bad_rank,
        n_presets=np.asarray(1, dtype=np.int64),
        probs_0=np.zeros((6,), dtype=np.float32),
        has_hs=np.asarray(False),
        has_he=np.asarray(False),
        has_off=np.asarray(False),
        has_card=np.asarray(False),
        has_trans=np.asarray(False),
        has_jump=np.asarray(False),
        has_audio_nz=np.asarray(False),
        saved_want_hold=np.asarray(False),
        saved_want_subslot=np.asarray(False),
        saved_want_card=np.asarray(False),
        saved_want_trans=np.asarray(False),
        saved_want_jump=np.asarray(False),
    )
    assert (
        member_cache_io.load_member_pack_cache(cache_dir, "bad_rank", n_presets=1)
        is None
    )
    assert not bad_rank.exists()

    bad_nz = cache_dir / "bad_nz.npz"
    np.savez_compressed(
        bad_nz,
        n_presets=np.asarray(1, dtype=np.int64),
        probs_0=probs[0],
        has_hs=np.asarray(False),
        has_he=np.asarray(False),
        has_off=np.asarray(False),
        has_card=np.asarray(False),
        has_trans=np.asarray(False),
        has_jump=np.asarray(False),
        has_audio_nz=np.asarray(True),
        audio_nz=np.ones((3,), dtype=bool),
        saved_want_hold=np.asarray(False),
        saved_want_subslot=np.asarray(False),
        saved_want_card=np.asarray(False),
        saved_want_trans=np.asarray(False),
        saved_want_jump=np.asarray(False),
    )
    assert (
        member_cache_io.load_member_pack_cache(cache_dir, "bad_nz", n_presets=1) is None
    )
    assert not bad_nz.exists()
