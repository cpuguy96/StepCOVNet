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
from stepcovnet.e2e_eval import stage1_cache, stage_helpers, types
from stepcovnet.stage1 import constants as itgpt_constants
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import ensemble, loaders, member_cache
from stepcovnet.stage1.models.families import conformer_families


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


def _make_tiny_model(
    seed: int,
    ckpt_path: pathlib.Path,
    *,
    with_vocab: bool = False,
    with_hmm_heads: bool = True,
) -> conformer_families.Stage1Conformer:
    torch.manual_seed(seed)
    model = conformer_families.Stage1Conformer(
        feature_dim=8,
        d_model=16,
        n_heads=2,
        n_layers=1,
        cnn_hidden=8,
        cond_dim=8,
        d_skip=8,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        n_frames_per_beat=24,
        hold_event_head=True,
        jump_event_head=True,
        subslot_offset_head=True,
        beat_cardinality_head=with_hmm_heads,
        beat_transition_head=with_hmm_heads,
        beat_vocab_size=(2 if with_vocab else 0),
    )
    if with_vocab:
        patterns = torch.zeros((2, itgpt_constants.N_SLOTS), dtype=torch.float32)
        patterns[1, 0] = 1.0
        model.beat_vocab_patterns = patterns  # type: ignore[assignment]
    model.eval()
    ckpt_path.write_bytes(f"ckpt-seed-{seed}".encode())
    model.checkpoint_path = str(ckpt_path)  # type: ignore[attr-defined]
    model.hold_event_end_active_loss_weight = 0.25  # type: ignore[attr-defined]
    model.subslot_offset_loss_weight = 0.25  # type: ignore[attr-defined]
    return model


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

    cache_dir = tmp_path / "cache"
    assert member_cache.load_member_pack_cache(cache_dir, key_a, n_presets=1) is None

    rng = np.random.default_rng(123)
    probs = [rng.uniform(0.499, 0.501, size=(6, 48)).astype(np.float32)]
    hs = [rng.uniform(0.0, 1.0, size=(6, 48)).astype(np.float32)]
    he = [rng.uniform(0.0, 1.0, size=(6, 48)).astype(np.float32)]
    off = [rng.uniform(-0.5, 0.5, size=(6, 48)).astype(np.float32)]
    jump = [rng.uniform(0.0, 1.0, size=(6, 48)).astype(np.float32)]
    card = [rng.normal(size=(6, 5)).astype(np.float32)]
    trans = [rng.uniform(0.0, 1.0, size=(6,)).astype(np.float32)]
    audio_nz = np.array([False, True, True, True, True, True], dtype=bool)

    pack_hold = member_cache.CachedMemberPack(
        probs=probs,
        hs=hs,
        he=he,
        audio_nz=audio_nz,
        saved_want_hold=True,
    )
    saved_path = member_cache.save_member_pack_cache(cache_dir, key_a, pack_hold)
    assert saved_path.is_file()

    loaded = member_cache.load_member_pack_cache(cache_dir, key_a, n_presets=1)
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

    # Upgrade with subslot, card, trans, jump while preserving earlier hs/he.
    pack_upgrade = member_cache.CachedMemberPack(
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
    member_cache.save_member_pack_cache(cache_dir, key_a, pack_upgrade, existing=loaded)
    upgraded = member_cache.load_member_pack_cache(cache_dir, key_a, n_presets=1)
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

    # n_presets mismatch unlinks incompatible entry cleanly.
    assert member_cache.load_member_pack_cache(cache_dir, key_a, n_presets=2) is None
    assert not saved_path.exists()

    # Corrupt zip file is unlinked and treated as miss.
    saved_path.write_bytes(b"not-a-valid-npz")
    assert member_cache.load_member_pack_cache(cache_dir, key_a, n_presets=1) is None
    assert not saved_path.exists()

    # Corrupt deflate stream (zlib.error) is also unlinked and treated as miss.
    saved_path.write_bytes(b"zlib-corrupt")
    with mock.patch.object(
        np, "load", side_effect=zlib.error("bad deflate stream"), autospec=True
    ):
        assert (
            member_cache.load_member_pack_cache(cache_dir, key_a, n_presets=1) is None
        )
    assert not saved_path.exists()

    # Budget pruning triggers when cache exceeds cap.
    disk_cache.reset_dir_size_tracker()
    stale = cache_dir / "stale.npz"
    stale.write_bytes(b"x" * 4096)
    old_ts = 1000.0
    os.utime(stale, (old_ts, old_ts))
    monkeypatch.setenv(disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR, "0.00000001")
    member_cache.save_member_pack_cache(
        cache_dir,
        key_a,
        member_cache.CachedMemberPack(probs=probs),
        existing=member_cache.CachedMemberPack(probs=[probs[0], probs[0]]),
    )
    assert not stale.exists()

    # Write error cleans up temporary sibling file cleanly.
    with (
        mock.patch.object(
            np,
            "savez_compressed",
            side_effect=OSError("disk full"),
            autospec=True,
        ),
        pytest.raises(OSError, match="disk full"),
    ):
        member_cache.save_member_pack_cache(
            cache_dir, "fail_key", member_cache.CachedMemberPack(probs=probs)
        )
    assert not list(cache_dir.glob(".fail_key.*.tmp.npz"))

    # Empty audio_nz helper coverage.
    assert member_cache.compute_audio_nonzero_mask(np.empty((0, 4, 8))).size == 0


def test_predict_pack_ensemble_member_cache_parity_and_swap(
    tmp_path: pathlib.Path,
) -> None:
    audio = tmp_path / "track.ogg"
    audio.write_bytes(b"dummy-audio")
    grid = _make_grid(n_beats=8, bpm=128.0, tracker="oracle")
    presets = [
        loaders.DifficultyPreset(
            name="hard:8:0",
            meter=8,
            target_density=1.2,
            allowed_slots=loaders.SLOTS_16TH_24TH,
        ),
        loaders.DifficultyPreset(
            name="challenge:11:1",
            meter=11,
            target_density=2.0,
            allowed_slots=loaders.SLOTS_16TH_24TH,
        ),
    ]
    m0 = _make_tiny_model(11, tmp_path / "m0.pt", with_vocab=True)
    m1 = _make_tiny_model(22, tmp_path / "m1.pt", with_vocab=False)
    m2 = _make_tiny_model(33, tmp_path / "m2.pt", with_vocab=False)
    hmm = _make_dummy_hmm_params()

    rng = np.random.default_rng(7)
    fixed_ssl = rng.normal(size=(8, 24, 8)).astype(np.float32)

    ssl_calls: list[int] = []

    def _fake_prepare_ssl(
        audio_path: str,
        grid_arg: beat_tracking.BeatGrid,
        itgpt_model: Any,
        **_kw: Any,
    ) -> tuple[np.ndarray, dict[int, np.ndarray], dict[tuple[str, int], np.ndarray]]:
        del audio_path, grid_arg
        n_members = (
            len(itgpt_model.models)
            if isinstance(itgpt_model, loaders.OnsetEnsembleModelWrapper)
            else 1
        )
        ssl_calls.append(n_members)
        return fixed_ssl.copy(), {24: fixed_ssl.copy()}, {}

    ens_base = loaders.OnsetEnsembleModelWrapper(
        models=(m0, m1),
        weights=(0.6, 0.4),
        hold_weights=(0.5, 0.5),
        jump_weights=(0.5, 0.5),
        intro_weights=(0.2, 0.8),
        intro_beats=4,
        beat_hmm_params=hmm,
        checkpoint_paths=(str(tmp_path / "m0.pt"), str(tmp_path / "m1.pt")),
    )
    ens_reweighted = loaders.OnsetEnsembleModelWrapper(
        models=(m0, m1),
        weights=(0.3, 0.7),
        hold_weights=(0.8, 0.2),
        jump_weights=(0.2, 0.8),
        intro_weights=(0.9, 0.1),
        intro_beats=4,
        beat_hmm_params=hmm,
        checkpoint_paths=(str(tmp_path / "m0.pt"), str(tmp_path / "m1.pt")),
    )
    ens_swapped = loaders.OnsetEnsembleModelWrapper(
        models=(m0, m2),
        weights=(0.6, 0.4),
        hold_weights=(0.5, 0.5),
        jump_weights=(0.5, 0.5),
        beat_hmm_params=hmm,
        checkpoint_paths=(str(tmp_path / "m0.pt"), str(tmp_path / "m2.pt")),
    )

    cache_dir = tmp_path / "s1_members"
    with (
        mock.patch.object(
            stage1_inference,
            "prepare_beat_ssl_for_onset_model",
            side_effect=_fake_prepare_ssl,
            autospec=True,
        ),
        mock.patch.object(
            ensemble,
            "predict_member_presets",
            wraps=ensemble.predict_member_presets,
            autospec=True,
        ) as spy_pred,
    ):
        # 1. Cold run populates cache for m0 & m1.
        hs_cold: dict[str, np.ndarray] = {}
        he_cold: dict[str, np.ndarray] = {}
        jp_cold: dict[str, np.ndarray] = {}
        with member_cache.member_cache_scope(cache_dir) as scope_cold:
            onsets_cold, _ = stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                ens_base,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                subslot_offset_scale=0.5,
                s1_beat_vocab_blend_weight=0.2,
                s1_beat_hmm_alpha=0.1,
                s1_beat_card_weight=0.25,
                filter_silence=False,
                device="cpu",
                out_hold_probs=hs_cold,
                out_hold_end_probs=he_cold,
                out_jump_probs=jp_cold,
            )
            assert scope_cold is not None
            assert (scope_cold.hits, scope_cold.misses) == (0, 2)
        assert ssl_calls == [2]
        assert spy_pred.call_count == 2

        # 2. Reweighted + different intro_weights + different threshold -> 2/2 HITs,
        # 0 SSL extractions, 0 model forward passes, bit-for-bit identical vs uncached!
        ssl_calls.clear()
        spy_pred.reset_mock()
        hs_hit: dict[str, np.ndarray] = {}
        he_hit: dict[str, np.ndarray] = {}
        jp_hit: dict[str, np.ndarray] = {}
        with member_cache.member_cache_scope(cache_dir) as scope_hit:
            onsets_hit, _ = stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                ens_reweighted,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.45,
                subslot_offset_scale=1.0,
                s1_beat_vocab_blend_weight=0.2,
                s1_beat_hmm_alpha=0.15,
                s1_beat_card_weight=0.4,
                filter_silence=False,
                device="cpu",
                out_hold_probs=hs_hit,
                out_hold_end_probs=he_hit,
                out_jump_probs=jp_hit,
            )
            assert scope_hit is not None
            assert (scope_hit.hits, scope_hit.misses) == (2, 0)
        assert ssl_calls == []
        assert spy_pred.call_count == 0

        # Compare bit-for-bit against uncached reference run.
        hs_ref: dict[str, np.ndarray] = {}
        he_ref: dict[str, np.ndarray] = {}
        jp_ref: dict[str, np.ndarray] = {}
        onsets_ref, _ = stage1_inference.predict_itgpt_pack_from_audio(
            str(audio),
            ens_reweighted,
            difficulties=presets,
            beat_grid=grid,
            threshold=0.45,
            subslot_offset_scale=1.0,
            s1_beat_vocab_blend_weight=0.2,
            s1_beat_hmm_alpha=0.15,
            s1_beat_card_weight=0.4,
            filter_silence=False,
            device="cpu",
            out_hold_probs=hs_ref,
            out_hold_end_probs=he_ref,
            out_jump_probs=jp_ref,
        )
        for p in presets:
            assert np.array_equal(onsets_hit[p.name], onsets_ref[p.name])
            assert np.array_equal(hs_hit[p.name], hs_ref[p.name])
            assert np.array_equal(he_hit[p.name], he_ref[p.name])
            assert np.array_equal(jp_hit[p.name], jp_ref[p.name])

        # 3. 1-of-2 slot swap (m1 -> m2): 1 HIT (m0), 1 MISS (m2), SSL extracted ONLY
        # for the 1 missed member, and output is bit-for-bit identical vs uncached!
        ssl_calls.clear()
        spy_pred.reset_mock()
        with member_cache.member_cache_scope(cache_dir) as scope_swap:
            onsets_swap, _ = stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                ens_swapped,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                subslot_offset_scale=0.5,
                s1_beat_vocab_blend_weight=0.2,
                s1_beat_hmm_alpha=0.1,
                s1_beat_card_weight=0.25,
                filter_silence=False,
                device="cpu",
            )
            assert scope_swap is not None
            assert (scope_swap.hits, scope_swap.misses) == (1, 1)
        assert ssl_calls == [1]
        assert spy_pred.call_count == 1

        onsets_swap_ref, _ = stage1_inference.predict_itgpt_pack_from_audio(
            str(audio),
            ens_swapped,
            difficulties=presets,
            beat_grid=grid,
            threshold=0.5,
            subslot_offset_scale=0.5,
            s1_beat_vocab_blend_weight=0.2,
            s1_beat_hmm_alpha=0.1,
            s1_beat_card_weight=0.25,
            filter_silence=False,
            device="cpu",
        )
        for p in presets:
            assert np.array_equal(onsets_swap[p.name], onsets_swap_ref[p.name])

        # 4. Zero-weight member 0 with defer_hmm_to_ensemble extracts member 0 for audio_nz.
        ens_zero0 = loaders.OnsetEnsembleModelWrapper(
            models=(m0, m1),
            weights=(0.0, 1.0),
            hold_weights=(0.0, 1.0),
            jump_weights=(0.0, 1.0),
            beat_hmm_params=hmm,
            checkpoint_paths=(str(tmp_path / "m0.pt"), str(tmp_path / "m1.pt")),
        )
        ssl_calls.clear()
        spy_pred.reset_mock()
        with member_cache.member_cache_scope(cache_dir) as scope_z0:
            onsets_z0, _ = stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                ens_zero0,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                s1_beat_hmm_alpha=0.1,
                filter_silence=False,
                device="cpu",
            )
            assert scope_z0 is not None
            assert (scope_z0.hits, scope_z0.misses) == (1, 0)
        assert ssl_calls == [1]
        assert spy_pred.call_count == 0
        assert all(p.name in onsets_z0 for p in presets)

        # 5. Non-preprobe path (out_raw_decode_context) still hits member cache after SSL.
        raw_ctx: dict[str, Any] = {}
        spy_pred.reset_mock()
        with member_cache.member_cache_scope(cache_dir) as scope_post:
            stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                ens_base,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                subslot_offset_scale=0.5,
                s1_beat_vocab_blend_weight=0.2,
                s1_beat_hmm_alpha=0.1,
                s1_beat_card_weight=0.25,
                filter_silence=False,
                device="cpu",
                out_raw_decode_context=raw_ctx,
            )
            assert scope_post is not None
            assert (scope_post.hits, scope_post.misses) == (2, 0)
        assert spy_pred.call_count == 0
        assert len(raw_ctx["raw_probs_by_key"]) == 2
        assert len(onsets_cold) == 2

        # 6. Ensemble partial-hit upgrade + no-hmm-aux HIT + member without HMM heads.
        m_no_hmm = _make_tiny_model(44, tmp_path / "m_no_hmm.pt", with_hmm_heads=False)
        ens_upgrade = loaders.OnsetEnsembleModelWrapper(
            models=(m0, m_no_hmm),
            weights=(0.5, 0.5),
            hold_weights=(0.5, 0.5),
            jump_weights=(0.5, 0.5),
            beat_hmm_params=hmm,
            checkpoint_paths=(str(tmp_path / "m0.pt"), str(tmp_path / "m_no_hmm.pt")),
        )
        upgrade_dir = tmp_path / "upgrade_members"
        with member_cache.member_cache_scope(upgrade_dir) as scope_u1:
            stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                ens_upgrade,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                s1_beat_hmm_alpha=0.0,
                filter_silence=False,
                device="cpu",
            )
            assert scope_u1 is not None
            assert (scope_u1.hits, scope_u1.misses) == (0, 2)
        # Re-run with hmm_alpha=0.0 and no jump -> HIT with member_hmm_aux is None.
        with member_cache.member_cache_scope(upgrade_dir) as scope_u2:
            stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                ens_upgrade,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                s1_beat_hmm_alpha=0.0,
                filter_silence=False,
                device="cpu",
            )
            assert scope_u2 is not None
            assert (scope_u2.hits, scope_u2.misses) == (2, 0)
        # Upgrade with hmm_alpha>0 + card_w>0 -> partial hit triggers merge & save.
        with member_cache.member_cache_scope(upgrade_dir) as scope_u3:
            stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                ens_upgrade,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                s1_beat_hmm_alpha=0.1,
                s1_beat_card_weight=0.25,
                filter_silence=False,
                device="cpu",
            )
            assert scope_u3 is not None
            assert (scope_u3.hits, scope_u3.misses) == (0, 2)
        # Second HMM run hits cache cleanly even for m_no_hmm (card=None, trans=None).
        with member_cache.member_cache_scope(upgrade_dir) as scope_u4:
            stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                ens_upgrade,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                s1_beat_hmm_alpha=0.1,
                s1_beat_card_weight=0.25,
                filter_silence=False,
                device="cpu",
            )
            assert scope_u4 is not None
            assert (scope_u4.hits, scope_u4.misses) == (2, 0)


def test_predict_pack_single_model_and_synthetic_and_mismatch(
    tmp_path: pathlib.Path,
) -> None:
    audio = tmp_path / "solo.ogg"
    audio.write_bytes(b"solo-audio")
    grid = _make_grid(n_beats=8, bpm=120.0, tracker="oracle")
    presets = [
        loaders.DifficultyPreset(
            name="expert:10:0",
            meter=10,
            target_density=1.5,
            allowed_slots=loaders.SLOTS_16TH_24TH,
        )
    ]
    m0 = _make_tiny_model(55, tmp_path / "solo.pt")
    rng = np.random.default_rng(9)
    fixed_ssl = rng.normal(size=(8, 24, 8)).astype(np.float32)

    def _fake_ssl(
        *_args: Any, **_kw: Any
    ) -> tuple[np.ndarray, dict[int, np.ndarray], dict[tuple[str, int], np.ndarray]]:
        return fixed_ssl.copy(), {24: fixed_ssl.copy()}, {}

    cache_dir = tmp_path / "solo_cache"
    with (
        mock.patch.object(
            stage1_inference,
            "prepare_beat_ssl_for_onset_model",
            side_effect=_fake_ssl,
            autospec=True,
        ) as mock_ssl,
        mock.patch.object(
            ensemble,
            "predict_member_presets",
            wraps=ensemble.predict_member_presets,
            autospec=True,
        ) as spy_pred,
    ):
        jp1: dict[str, np.ndarray] = {}
        with member_cache.member_cache_scope(cache_dir) as scope1:
            o1, _ = stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                m0,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                filter_silence=False,
                device="cpu",
                out_jump_probs=jp1,
            )
            assert scope1 is not None
            assert (scope1.hits, scope1.misses) == (0, 1)
        assert mock_ssl.call_count == 1
        assert spy_pred.call_count == 1

        # Second call hits cache with zero SSL extraction & zero forward pass.
        mock_ssl.reset_mock()
        spy_pred.reset_mock()
        jp2: dict[str, np.ndarray] = {}
        with member_cache.member_cache_scope(cache_dir) as scope2:
            o2, _ = stage1_inference.predict_itgpt_pack_from_audio(
                str(audio),
                m0,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                filter_silence=False,
                device="cpu",
                out_jump_probs=jp2,
            )
            assert scope2 is not None
            assert (scope2.hits, scope2.misses) == (1, 0)
        assert mock_ssl.call_count == 0
        assert spy_pred.call_count == 0
        assert np.array_equal(o1["expert:10:0"], o2["expert:10:0"])
        assert np.array_equal(jp1["expert:10:0"], jp2["expert:10:0"])

    # Synthetic model without checkpoint_path bypasses cache cleanly.
    synth = _make_tiny_model(66, tmp_path / "synth.pt")
    del synth.checkpoint_path
    with (
        mock.patch.object(
            stage1_inference,
            "prepare_beat_ssl_for_onset_model",
            side_effect=_fake_ssl,
            autospec=True,
        ),
        member_cache.member_cache_scope(cache_dir) as scope_synth,
    ):
        stage1_inference.predict_itgpt_pack_from_audio(
            str(audio),
            synth,
            difficulties=presets,
            beat_grid=grid,
            filter_silence=False,
            device="cpu",
        )
        assert scope_synth is not None
        assert (scope_synth.hits, scope_synth.misses) == (0, 0)

    # Mismatched SSL beat length vs grid.n_beats falls back cleanly to post-specs.
    short_ssl = rng.normal(size=(6, 24, 8)).astype(np.float32)
    with (
        mock.patch.object(
            stage1_inference,
            "prepare_beat_ssl_for_onset_model",
            return_value=(short_ssl, {24: short_ssl}, {}),
            autospec=True,
        ),
        member_cache.member_cache_scope(tmp_path / "mismatch_cache") as scope_mm,
    ):
        stage1_inference.predict_itgpt_pack_from_audio(
            str(audio),
            m0,
            difficulties=presets,
            beat_grid=grid,
            filter_silence=False,
            device="cpu",
        )
        assert scope_mm is not None
        assert (scope_mm.hits, scope_mm.misses) == (0, 1)

    # Partial-hit ensemble where subset extract_model returns actual_orig_n_beats != grid.n_beats
    # must re-extract the full ensemble so previously-hit member 0 gets its own features.
    m1 = _make_tiny_model(77, tmp_path / "m1_mm.pt")
    m0.mert_cache_suffix = ".mert_a.npy"  # type: ignore[attr-defined]
    m1.mert_cache_suffix = ".mert_b.npy"  # type: ignore[attr-defined]
    ens_mm = loaders.OnsetEnsembleModelWrapper(
        models=(m0, m1),
        weights=(0.5, 0.5),
        beat_hmm_params=_make_dummy_hmm_params(),
        checkpoint_paths=(str(tmp_path / "solo.pt"), str(tmp_path / "m1_mm.pt")),
    )
    mm_dir = tmp_path / "partial_mm_cache"
    # Populate ONLY m0 for grid.n_beats == 8.
    with (
        mock.patch.object(
            stage1_inference,
            "prepare_beat_ssl_for_onset_model",
            return_value=(fixed_ssl, {24: fixed_ssl}, {(".mert_a.npy", 24): fixed_ssl}),
            autospec=True,
        ),
        member_cache.member_cache_scope(mm_dir),
    ):
        stage1_inference.predict_itgpt_pack_from_audio(
            str(audio),
            m0,
            difficulties=presets,
            beat_grid=grid,
            filter_silence=False,
            device="cpu",
        )

    ssl_a = rng.normal(size=(6, 24, 8)).astype(np.float32) + 2.0
    ssl_b = rng.normal(size=(6, 24, 8)).astype(np.float32) - 2.0
    extracted_counts: list[int] = []

    def _mismatch_ssl(
        _audio: str, _grid: beat_tracking.BeatGrid, model_arg: Any, **_kw: Any
    ) -> tuple[np.ndarray, dict[int, np.ndarray], dict[tuple[str, int], np.ndarray]]:
        members = (
            list(model_arg.models)
            if isinstance(model_arg, loaders.OnsetEnsembleModelWrapper)
            else [model_arg]
        )
        extracted_counts.append(len(members))
        by_sfx: dict[tuple[str, int], np.ndarray] = {}
        for m in members:
            sfx = getattr(m, "mert_cache_suffix", ".mert_a.npy")
            by_sfx[(sfx, 24)] = ssl_a if sfx == ".mert_a.npy" else ssl_b
        prim = ssl_a if len(members) == 2 else ssl_b
        return prim, {24: prim}, by_sfx

    with (
        mock.patch.object(
            stage1_inference,
            "prepare_beat_ssl_for_onset_model",
            side_effect=_mismatch_ssl,
            autospec=True,
        ),
        member_cache.member_cache_scope(mm_dir) as scope_pm,
    ):
        out_pm, _ = stage1_inference.predict_itgpt_pack_from_audio(
            str(audio),
            ens_mm,
            difficulties=presets,
            beat_grid=grid,
            s1_beat_hmm_alpha=0.0,
            filter_silence=False,
            device="cpu",
        )
        assert scope_pm is not None
        assert (scope_pm.hits, scope_pm.misses) == (0, 2)
    # First extracted subset [m1] (len 1), saw length mismatch 6 != 8, then re-extracted full ensemble (len 2)!
    assert extracted_counts == [1, 2]
    assert "expert:10:0" in out_pm

    # Now m0 is cached for BOTH 8 beats AND 6 beats; next mismatch with fresh m2 only extracts [m2] once!
    m2_mm = _make_tiny_model(88, tmp_path / "m2_mm.pt")
    m2_mm.mert_cache_suffix = ".mert_b.npy"  # type: ignore[attr-defined]
    ens_mm2 = loaders.OnsetEnsembleModelWrapper(
        models=(m0, m2_mm),
        weights=(0.5, 0.5),
        checkpoint_paths=(str(tmp_path / "solo.pt"), str(tmp_path / "m2_mm.pt")),
    )
    extracted_counts.clear()
    with (
        mock.patch.object(
            stage1_inference,
            "prepare_beat_ssl_for_onset_model",
            side_effect=_mismatch_ssl,
            autospec=True,
        ),
        member_cache.member_cache_scope(mm_dir) as scope_pm2,
    ):
        stage1_inference.predict_itgpt_pack_from_audio(
            str(audio),
            ens_mm2,
            difficulties=presets,
            beat_grid=grid,
            s1_beat_hmm_alpha=0.0,
            filter_silence=False,
            device="cpu",
        )
        assert scope_pm2 is not None
        assert (scope_pm2.hits, scope_pm2.misses) == (1, 1)
    assert extracted_counts == [1]


def test_stage_helpers_activates_member_cache_scope(tmp_path: pathlib.Path) -> None:
    grid = _make_grid(n_beats=6, bpm=120.0, tracker="oracle")
    chart = types.E2eChartGroundTruth(
        song_key="song_a",
        normalized_id="song_a",
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0, 1.5], dtype=np.float64),
        gt_arrow_codes=np.array([1, 2, 4], dtype=np.int64),
        n_gt_beats=6,
        target_density=1.5,
        gt_beats=np.array([1.0, 2.0, 3.0], dtype=np.float64),
    )
    song = types.E2eSongGroup(
        song_key="song_a",
        normalized_id="song_a",
        audio_path=str(tmp_path / "song_a.ogg"),
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )
    observed_dirs: list[pathlib.Path | None] = []

    def _fake_pack(
        audio_path: str,
        onset_model: Any,
        *,
        difficulties: Any,
        out_hold_probs: dict[str, np.ndarray] | None = None,
        **_kw: Any,
    ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
        del audio_path, onset_model
        observed_dirs.append(member_cache.get_active_member_cache_dir())
        out = {
            p.name: np.array([0.5, 1.0, 1.5], dtype=np.float64) for p in difficulties
        }
        if out_hold_probs is not None:
            for p in difficulties:
                out_hold_probs[p.name] = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        return out, grid

    m0 = _make_tiny_model(77, tmp_path / "m_helper.pt")
    cache = stage1_cache.E2eStage1Cache(tmp_path / "e2e_cache", onset_fingerprint="fp1")
    decoding = types.E2eDecodingConfig(selection_s1_hold_prior_alpha=0.5)

    with mock.patch.object(
        stage1_inference,
        "predict_itgpt_pack_from_audio",
        side_effect=_fake_pack,
        autospec=True,
    ):
        stage_helpers.resolve_song_onsets_for_mode(
            song,
            mode=types.MODE_ORACLE_ONSETS,
            grid=grid,
            onset_model=m0,
            decoding=decoding,
            cache=cache,
            device="cpu",
            out_hold_probs=[],
        )
        stage_helpers.resolve_song_onsets_for_mode(
            song,
            mode=types.MODE_ORACLE_GRID,
            grid=grid,
            onset_model=m0,
            decoding=decoding,
            cache=cache,
            device="cpu",
            out_hold_probs=[],
        )
    expected_dir = tmp_path / "e2e_cache" / "s1_members"
    assert observed_dirs == [expected_dir, expected_dir]
