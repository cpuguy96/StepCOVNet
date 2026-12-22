from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.stage2 import kind_planner as kp
from stepcovnet.stage2 import kind_planner_features as kpf


def test_rhythm_and_audio_features_have_zero_gt_arrow_leakage() -> None:
    beats = np.array([0.0, 0.5, 1.0, 2.0, 2.25, 3.0], dtype=np.float64)
    times = beats * 0.5
    r1 = kpf.extract_rhythm_features(
        beats, times, difficulty="hard", meter=10, bpm=120.0, density=2.0
    )
    assert r1.shape == (6, kpf.RHYTHM_BASE_DIM)
    assert np.all(np.isfinite(r1))

    song_muq = np.random.default_rng(0).standard_normal((250, 16)).astype(np.float16)
    sus = kpf.extract_muq_sustain_scalars(song_muq, times)
    assert sus.shape == (6, kpf.MUQ_SUSTAIN_SCALAR_DIM)
    assert np.all(np.isfinite(sus))

    uniq = np.array([0, 25, 50, 100, 112, 150], dtype=np.int64)
    m = kpf.extract_muq_unique_frames(song_muq, uniq)
    assert m.shape == (6, 32)
    assert m.dtype == np.float16

    stems = np.random.default_rng(1).standard_normal((6, 48, 36)).astype(np.float16)
    s = kpf.extract_stems48_step_features(stems, beats)
    assert s.shape == (6, kpf.STEMS_POOLED_DIM)
    assert s.dtype == np.float16
    assert np.all(np.isfinite(s))


def test_bidirectional_planner_forward_backward_with_and_without_stems() -> None:
    for use_stems in (False, True):
        cfg = kp.KindPlannerConfig(
            d_model=32,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            conv_kernel=5,
            dropout=0.1,
            audio_dropout=0.1,
            use_stems48=use_stems,
            muq_dim=24,
            stems_dim=30,
        )
        model = kp.BidirectionalNoteKindPlanner(cfg)
        rhythm = torch.randn(2, 16, cfg.rhythm_dim)
        muq = torch.randn(2, 16, cfg.muq_dim)
        stems = torch.randn(2, 16, cfg.stems_dim) if use_stems else None
        valid = torch.ones(2, 16, dtype=torch.bool)
        valid[1, 11:] = False

        out = model(rhythm, muq, valid_mask=valid, stems=stems)
        assert out["kind_logits"].shape == (2, 16, 4)
        assert out["hold_active_logits"].shape == (2, 16)
        assert out["is_jump_logits"].shape == (2, 16)
        loss = (
            out["kind_logits"].sum()
            + out["hold_active_logits"].sum()
            + out["is_jump_logits"].sum()
        )
        loss.backward()
        assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_causal_planner_has_zero_future_leakage() -> None:
    cfg = kp.KindPlannerConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        ffn_mult=2,
        conv_kernel=5,
        dropout=0.0,
        audio_dropout=0.0,
        use_stems48=True,
        causal=True,
        muq_dim=24,
        stems_dim=30,
    )
    model = kp.BidirectionalNoteKindPlanner(cfg).eval()
    g = torch.Generator().manual_seed(0)
    rhythm = torch.randn(2, 16, cfg.rhythm_dim, generator=g)
    muq = torch.randn(2, 16, cfg.muq_dim, generator=g)
    stems = torch.randn(2, 16, cfg.stems_dim, generator=g)
    valid = torch.ones(2, 16, dtype=torch.bool)
    valid[1, 13:] = False

    rhythm2 = rhythm.clone()
    muq2 = muq.clone()
    stems2 = stems.clone()
    rhythm2[:, 8:] = torch.randn_like(rhythm2[:, 8:])
    muq2[:, 8:] = torch.randn_like(muq2[:, 8:])
    stems2[:, 8:] = torch.randn_like(stems2[:, 8:])

    with torch.no_grad():
        o1 = model(rhythm, muq, valid_mask=valid, stems=stems)
        o2 = model(rhythm2, muq2, valid_mask=valid, stems=stems2)
    for k in ("kind_logits", "hold_active_logits", "is_jump_logits"):
        assert torch.allclose(o1[k][:, :8], o2[k][:, :8], atol=1e-5)
        assert not torch.allclose(o1[k][:, 8:], o2[k][:, 8:], atol=1e-3)


def test_viterbi_enforces_legality_and_recovers_joint_hold_span() -> None:
    # Step 0 tries to emit hold_end (illegal from free state); Step 4 tries to start dangling hold
    logits = np.array(
        [
            [0.0, -2.0, -2.0, 5.0],  # illegal HE must be blocked -> Tap
            [1.0, -2.0, 0.8, -3.0],  # marginal HS (slightly below Tap)
            [2.0, -2.0, -3.0, -3.0],  # tap during active hold
            [-1.0, -2.0, -3.0, 3.0],  # strong HE
            [0.0, -2.0, 5.0, -3.0],  # dangling HS on last step must be blocked -> Tap
        ],
        dtype=np.float64,
    )
    # Strong hold_active signal across [1..3) should pull Step 1 -> HS and Step 3 -> HE
    hold_active = np.array([-4.0, 4.0, 4.0, -4.0, -4.0], dtype=np.float64)
    decoded = kp.viterbi_decode_note_kinds(logits, hold_active, w_hold_active=1.0)
    assert decoded.tolist() == [0, 2, 0, 3, 0]

    metrics = kp.evaluate_note_kind_predictions([decoded], [np.array([0, 2, 0, 3, 0])])
    assert metrics["kind_acc"] == 1.0
    assert metrics["hold_start_f1"] == 1.0
    assert metrics["hold_end_f1"] == 1.0
    assert metrics["illegal_he"] == 0.0
    assert metrics["dangling_holds"] == 0.0


def test_predict_chart_kind_priors_leak_free_and_blocks_missing_stems(
    tmp_path: pathlib.Path,
) -> None:
    real_grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
        bpm=120.0,
        tracker="beat_this",
    )

    audio_path = tmp_path / "song.ogg"
    audio_path.write_bytes(b"")
    muq = np.random.default_rng(7).standard_normal((250, 16)).astype(np.float16)
    np.save(tmp_path / "song.muq.npy", muq)

    # 1) MuQ-only checkpoint works purely from times_sec + beat_grid
    cfg_muq = kp.KindPlannerConfig(
        d_model=16,
        n_heads=4,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        use_stems48=False,
        muq_dim=32,
    )
    m_muq = kp.BidirectionalNoteKindPlanner(cfg_muq)
    ckpt_muq = tmp_path / "planner_muq.pt"
    torch.save(
        {
            "model_state_dict": m_muq.state_dict(),
            "model_cfg": dataclasses.asdict(cfg_muq),
        },
        ckpt_muq,
    )
    times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    p_hs, p_he, p_jmp = kp.predict_chart_kind_priors(
        ckpt_muq,
        times_sec=times,
        beat_grid=real_grid,
        audio_path=audio_path,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
    )
    for arr in (p_hs, p_he, p_jmp):
        assert arr.shape == (4,)
        assert arr.dtype == np.float32
        assert np.all((arr >= 0.0) & (arr <= 1.0))

    # 2) stems48 checkpoint MUST refuse implicit GT-grid disk load
    cfg_st = kp.KindPlannerConfig(
        d_model=16,
        n_heads=4,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        use_stems48=True,
        muq_dim=32,
        stems_dim=180,
    )
    m_st = kp.BidirectionalNoteKindPlanner(cfg_st)
    ckpt_st = tmp_path / "planner_stems.pt"
    torch.save(
        {
            "model_state_dict": m_st.state_dict(),
            "model_cfg": dataclasses.asdict(cfg_st),
        },
        ckpt_st,
    )
    with pytest.raises(ValueError, match="requires stems48"):
        kp.predict_chart_kind_priors(
            ckpt_st,
            times_sec=times,
            beat_grid=real_grid,
            audio_path=audio_path,
            difficulty="hard",
            meter=10,
            target_density=2.0,
            device="cpu",
        )


def test_non_causal_planner_is_padding_invariant() -> None:
    cfg = kp.KindPlannerConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        ffn_mult=2,
        conv_kernel=5,
        dropout=0.0,
        audio_dropout=0.0,
        use_stems48=False,
        causal=False,
        muq_dim=24,
    )
    model = kp.BidirectionalNoteKindPlanner(cfg).eval()
    g = torch.Generator().manual_seed(123)
    rhythm = torch.randn(1, 12, cfg.rhythm_dim, generator=g)
    muq = torch.randn(1, 12, cfg.muq_dim, generator=g)
    valid_short = torch.ones(1, 12, dtype=torch.bool)

    rhythm_pad = torch.cat(
        [rhythm, torch.randn(1, 6, cfg.rhythm_dim, generator=g) * 5.0], dim=1
    )
    muq_pad = torch.cat([muq, torch.randn(1, 6, cfg.muq_dim, generator=g) * 5.0], dim=1)
    valid_pad = torch.cat([valid_short, torch.zeros(1, 6, dtype=torch.bool)], dim=1)

    with torch.no_grad():
        o_short = model(rhythm, muq, valid_mask=valid_short)
        o_pad = model(rhythm_pad, muq_pad, valid_mask=valid_pad)
    for k in ("kind_logits", "hold_active_logits", "is_jump_logits"):
        assert torch.allclose(o_short[k], o_pad[k][:, :12], atol=1e-5)


def test_viterbi_default_blocks_double_he_and_target_masks_empty_code() -> None:
    # Default allow_stay_holding_on_he=False must forbid back-to-back HE without a new HS.
    logits = np.array(
        [
            [-1.0, -2.0, 4.0, -3.0],  # HS
            [-1.0, -2.0, -3.0, 4.0],  # HE (closes hold)
            [0.0, -2.0, -3.0, 4.0],  # second HE must be blocked -> Tap
        ],
        dtype=np.float64,
    )
    decoded = kp.viterbi_decode_note_kinds(logits)
    assert decoded.tolist() == [2, 3, 0]

    # Empty/pad code (kind==4) maps to ignore_index=-100 instead of silently clipping to HE (3).
    kind_4, _, _ = kpf.extract_note_kind_targets(
        np.array([0, 1], dtype=np.int64), np.zeros((2, 4), dtype=np.float32)
    )
    assert int(kind_4[0]) == -100
    assert int(kind_4[1]) in (0, 1, 2, 3)


def test_kind_planner_edge_cases_viterbi_and_stems_predict(
    tmp_path: pathlib.Path,
) -> None:
    cfg_st = kp.KindPlannerConfig(
        d_model=16,
        n_heads=4,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        use_stems48=True,
        muq_dim=32,
        stems_dim=kpf.STEMS_POOLED_DIM,
    )
    model_st = kp.BidirectionalNoteKindPlanner(cfg_st).eval()
    with pytest.raises(ValueError, match="stems tensor is required"):
        model_st(
            torch.zeros(1, 4, cfg_st.rhythm_dim),
            torch.zeros(1, 4, cfg_st.muq_dim),
            valid_mask=torch.ones(1, 4, dtype=torch.bool),
            stems=None,
        )

    assert kp.viterbi_decode_note_kinds(np.zeros((0, 4))).shape == (0,)
    assert kp.viterbi_decode_note_kinds(
        np.array([[0.0, 2.0, 1.0, 1.0]], dtype=np.float64)
    ).tolist() == [1]

    # Holding state chooses jump (1) when p1 > p0 and stays holding on HE when enabled.
    logits_stay = np.array(
        [
            [-2.0, -2.0, 5.0, -3.0],
            [-2.0, 4.0, -2.0, -3.0],
            [-2.0, -2.0, -2.0, 5.0],
            [-2.0, -2.0, -2.0, 5.0],
        ],
        dtype=np.float64,
    )
    dec_stay = kp.viterbi_decode_note_kinds(logits_stay, allow_stay_holding_on_he=True)
    assert dec_stay.tolist() == [2, 1, 3, 3]

    bad_metrics = kp.evaluate_note_kind_predictions(
        [np.array([3, 2], dtype=np.int64)],
        [np.array([0, 0], dtype=np.int64)],
    )
    assert bad_metrics["illegal_he"] == 1.0
    assert bad_metrics["dangling_holds"] == 1.0

    # Empty times_sec returns empty float32 arrays immediately.
    real_grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
        bpm=120.0,
        tracker="beat_this",
    )
    empty_out = kp.predict_chart_kind_priors(
        tmp_path / "unused.pt",
        times_sec=np.zeros((0,), dtype=np.float64),
        beat_grid=real_grid,
        audio_path=tmp_path / "missing.ogg",
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
    )
    assert all(a.shape == (0,) and a.dtype == np.float32 for a in empty_out)

    ckpt_st = tmp_path / "planner_st_ok.pt"
    torch.save(
        {
            "model_state_dict": model_st.state_dict(),
            "model_cfg": dataclasses.asdict(cfg_st),
        },
        ckpt_st,
    )
    # Missing .muq.npy raises FileNotFoundError (and hits cache on second call).
    missing_audio = tmp_path / "no_muq.ogg"
    missing_audio.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="Missing .muq.npy"):
        kp.predict_chart_kind_priors(
            ckpt_st,
            times_sec=np.array([0.5, 1.0], dtype=np.float64),
            beat_grid=real_grid,
            audio_path=missing_audio,
            difficulty="hard",
            meter=10,
            target_density=2.0,
            device="cpu",
            stems48=np.zeros((real_grid.n_beats, 48, 36), dtype=np.float16),
        )

    audio_ok = tmp_path / "ok.ogg"
    audio_ok.write_bytes(b"")
    np.save(
        tmp_path / "ok.muq.npy",
        np.random.default_rng(3).standard_normal((250, 16)).astype(np.float16),
    )
    p_hs, p_he, p_jmp = kp.predict_chart_kind_priors(
        ckpt_st,
        times_sec=np.array([0.5, 1.0, 1.5], dtype=np.float64),
        beat_grid=real_grid,
        audio_path=audio_ok,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
        stems48=np.zeros((real_grid.n_beats, 48, 36), dtype=np.float16),
    )
    assert p_hs.shape == (3,)
    assert p_he.shape == (3,)
    assert p_jmp.shape == (3,)


def test_kind_planner_requires_stems48_and_pickup_beat_alignment(
    tmp_path: pathlib.Path,
) -> None:
    assert kp.kind_planner_requires_stems48(None) is False

    audio_path = tmp_path / "pickup.ogg"
    audio_path.write_bytes(b"")
    muq = np.zeros((300, 16), dtype=np.float16)
    np.save(tmp_path / "pickup.muq.npy", muq)

    cfg_muq = kp.KindPlannerConfig(
        d_model=16,
        n_heads=4,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        use_stems48=False,
        muq_dim=32,
    )
    ckpt_muq = tmp_path / "muq_only.pt"
    torch.save(
        {
            "model_state_dict": kp.BidirectionalNoteKindPlanner(cfg_muq).state_dict(),
            "model_cfg": dataclasses.asdict(cfg_muq),
        },
        ckpt_muq,
    )
    assert kp.kind_planner_requires_stems48(ckpt_muq) is False

    cfg_st = kp.KindPlannerConfig(
        d_model=16,
        n_heads=4,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        use_stems48=True,
        muq_dim=32,
        stems_dim=180,
    )
    torch.manual_seed(0)
    m_st = kp.BidirectionalNoteKindPlanner(cfg_st)
    ckpt_st = tmp_path / "with_stems.pt"
    torch.save(
        {
            "model_state_dict": m_st.state_dict(),
            "model_cfg": dataclasses.asdict(cfg_st),
        },
        ckpt_st,
    )
    assert kp.kind_planner_requires_stems48(ckpt_st) is True

    # Pickup grid: beat_times starts at 0.5s, first downbeat is beat index 2 (t=1.5s).
    pickup_grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.5, 4.5, 0.5, dtype=np.float64),
        downbeat_times=np.array([1.5, 3.5], dtype=np.float64),
        bpm=120.0,
        tracker="beat_this",
    )
    times = np.array([1.5, 2.0, 2.5], dtype=np.float64)

    # Wrong n_beats (e.g. GT-grid length mismatch) must fail closed.
    with pytest.raises(ValueError, match="does not match beat_grid.n_beats"):
        kp.predict_chart_kind_priors(
            ckpt_st,
            times_sec=times,
            beat_grid=pickup_grid,
            audio_path=audio_path,
            difficulty="hard",
            meter=10,
            target_density=2.0,
            device="cpu",
            stems48=np.zeros((6, 48, 36), dtype=np.float16),
        )

    # Wrong channel shape must fail closed.
    with pytest.raises(ValueError, match="Expected beat_grid-aligned stems48 shape"):
        kp.predict_chart_kind_priors(
            ckpt_st,
            times_sec=times,
            beat_grid=pickup_grid,
            audio_path=audio_path,
            difficulty="hard",
            meter=10,
            target_density=2.0,
            device="cpu",
            stems48=np.zeros((8, 48, 24), dtype=np.float16),
        )

    # Anchor alignment proof: t=1.5s is beat_times[2], NOT beat_times[0].
    # Perturbing beat 0 alone (far before t=1.5s pre-window) must leave outputs identical,
    # whereas perturbing beat 2 (at t=1.5s) must change the predictions.
    stems_zero = np.zeros((8, 48, 36), dtype=np.float16)
    stems_beat0 = stems_zero.copy()
    stems_beat0[0, :24, :] = 5.0
    stems_beat2 = stems_zero.copy()
    stems_beat2[2, :24, :] = 5.0

    p_zero = kp.predict_chart_kind_priors(
        ckpt_st,
        times_sec=times,
        beat_grid=pickup_grid,
        audio_path=audio_path,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
        stems48=stems_zero,
    )
    p_b0 = kp.predict_chart_kind_priors(
        ckpt_st,
        times_sec=times,
        beat_grid=pickup_grid,
        audio_path=audio_path,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
        stems48=stems_beat0,
    )
    p_b2 = kp.predict_chart_kind_priors(
        ckpt_st,
        times_sec=times,
        beat_grid=pickup_grid,
        audio_path=audio_path,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
        stems48=stems_beat2,
    )
    for a, b in zip(p_zero, p_b0, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6)
    assert any(
        not np.allclose(a, b, atol=1e-5) for a, b in zip(p_zero, p_b2, strict=True)
    )

    # Preloaded song_muq works even when no sibling .muq.npy exists on disk (e.g. raw OOD/user audio).
    raw_audio = tmp_path / "no_sidecar.ogg"
    raw_audio.write_bytes(b"")
    p_preloaded = kp.predict_chart_kind_priors(
        ckpt_muq,
        times_sec=times,
        beat_grid=pickup_grid,
        audio_path=raw_audio,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
        song_muq=muq,
    )
    for arr in p_preloaded:
        assert arr.shape == (3,)
        assert arr.dtype == np.float32
        assert np.all((arr >= 0.0) & (arr <= 1.0))

    # 3D preloaded song_muq (T, layers, D) collapses over layer axis=1 cleanly.
    muq_nz = np.random.default_rng(7).standard_normal((300, 16)).astype(np.float32)
    p_ref_2d = kp.predict_chart_kind_priors(
        ckpt_muq,
        times_sec=times,
        beat_grid=pickup_grid,
        audio_path=raw_audio,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
        song_muq=muq_nz,
    )
    p_preloaded_3d = kp.predict_chart_kind_priors(
        ckpt_muq,
        times_sec=times,
        beat_grid=pickup_grid,
        audio_path=raw_audio,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
        song_muq=np.stack([muq_nz - 1.0, muq_nz + 1.0], axis=1),
    )
    for a, b in zip(p_ref_2d, p_preloaded_3d, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5)

    # Empty beat_times fallback uses already-computed beats array directly (line 646).
    import types as py_types

    empty_bt_grid = py_types.SimpleNamespace(
        beat_times=np.array([], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        times_to_beats=lambda t: np.asarray(t, dtype=np.float64) * 2.0,
    )
    p_fallback = kp.predict_chart_kind_priors(
        ckpt_st,
        times_sec=times,
        beat_grid=empty_bt_grid,  # type: ignore[arg-type]
        audio_path=raw_audio,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
        stems48=stems_zero,
        song_muq=muq,
    )
    assert all(arr.shape == (3,) for arr in p_fallback)
