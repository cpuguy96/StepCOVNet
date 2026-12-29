from __future__ import annotations

import dataclasses
import pathlib
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.stage2 import kind_planner as kp
from stepcovnet.stage2.kind_planner import features as kpf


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


def test_posteriors_and_prior_normalized_logodds_fusion(
    tmp_path: pathlib.Path,
) -> None:
    from stepcovnet.stage2 import constants as s2_const  # noqa: PLC0415
    from stepcovnet.stage2.evaluation import sampling  # noqa: PLC0415

    # Exact zero delta when Stage-2A matches training prior pi_train
    pi_row = np.concatenate(
        [kp.STAGE2A_LOG_TRAIN_KIND_PRIOR[None], np.zeros((1, 1), dtype=np.float32)],
        axis=-1,
    )
    d_zero = sampling.compute_s2a_logodds_kind_deltas(pi_row, 0, beta=0.6)
    assert d_zero is not None
    np.testing.assert_allclose(d_zero, np.zeros(4, dtype=np.float32), atol=1e-6)

    # Disabled when beta=0
    assert sampling.compute_s2a_logodds_kind_deltas(pi_row, 0, beta=0.0) is None

    # High hold_start prob (0.30 vs pi_train 0.0753) gives strictly positive HS shift
    p_hi_hs = np.array([0.60, 0.04, 0.30, 0.06], dtype=np.float64)
    post = np.concatenate(
        [np.log(p_hi_hs)[None], np.array([[1.2]], dtype=np.float64)], axis=-1
    ).astype(np.float32)
    deltas = sampling.compute_s2a_logodds_kind_deltas(post, 0, beta=0.5)
    assert deltas is not None and deltas.shape == (4,)
    assert float(deltas[2]) > 0.5  # HS boosted (unlike fixed-center 0.48 suppression!)
    assert float(deltas[0]) < 0.0  # Tap slightly reduced relative to prior

    raw = np.zeros((s2_const.N_ARROW_CLASSES,), dtype=np.float32)
    shifted = sampling.apply_s2a_logodds_kind_deltas(raw, deltas)
    assert shifted[0] == 0.0  # empty class untouched
    for k in range(4):
        idx = np.flatnonzero(np.equal(s2_const.ARROW_TO_NOTE_KIND, k))
        np.testing.assert_allclose(shifted[idx], deltas[k], atol=1e-6)

    with pytest.raises(ValueError, match="s2a_logodds_beta"):
        sampling.validate_s2a_logodds_beta(-0.1)

    # predict_chart_kind_priors_and_posteriors matches predict_chart_kind_priors
    audio_path = tmp_path / "post.ogg"
    audio_path.write_bytes(b"")
    muq = np.zeros((200, 16), dtype=np.float16)
    np.save(tmp_path / "post.muq.npy", muq)
    cfg = kp.KindPlannerConfig(
        d_model=16,
        n_heads=4,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        use_stems48=False,
        muq_dim=32,
    )
    ckpt = tmp_path / "post_muq.pt"
    torch.save(
        {
            "model_state_dict": kp.BidirectionalNoteKindPlanner(cfg).state_dict(),
            "model_cfg": dataclasses.asdict(cfg),
        },
        ckpt,
    )
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
        bpm=120.0,
        tracker="beat_this",
    )
    times = np.array([0.5, 1.0, 1.5], dtype=np.float64)
    hs1, he1, jmp1, post5 = kp.predict_chart_kind_priors_and_posteriors(
        ckpt,
        times_sec=times,
        beat_grid=grid,
        audio_path=audio_path,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
    )
    assert post5.shape == (3, kp.STAGE2A_POSTERIOR_DIM)
    assert post5.dtype == np.float32
    np.testing.assert_allclose(np.exp(post5[:, 2]), hs1, atol=1e-6)
    np.testing.assert_allclose(np.exp(post5[:, 3]), he1, atol=1e-6)
    np.testing.assert_allclose(np.sum(np.exp(post5[:, :4]), axis=-1), 1.0, atol=1e-5)
    assert jmp1.shape == (3,)


def test_s2a_kind_marginal_pool_is_exact_geometric_mean_and_preserves_within_kind() -> (
    None
):
    """Calibrated log-linear pooling matches p_s2**(1-w) * p_s2a**w with zero double-counting."""
    from stepcovnet.stage2 import constants as s2_const
    from stepcovnet.stage2 import hold_state
    from stepcovnet.stage2.evaluation import sampling

    rng = np.random.default_rng(13)
    raw = rng.normal(0.0, 1.5, size=(s2_const.N_ARROW_CLASSES,)).astype(np.float32)
    # Legal mask where no hold is active (hold_end classes are illegal).
    legal = hold_state.valid_action_mask(
        np.zeros((s2_const.N_PANELS,), dtype=np.float32), is_last_step=False
    )

    # Compute Stage-2's current legal note-kind marginals over active kinds 0..3.
    probs_s2 = np.zeros_like(raw, dtype=np.float64)
    leg_logits = raw[legal].astype(np.float64)
    leg_logits -= np.max(leg_logits)
    leg_p = np.exp(leg_logits)
    leg_p /= np.sum(leg_p)
    probs_s2[legal] = leg_p
    p_s2_k = sampling.NOTE_KIND_MASK_MAT[: s2_const.N_ACTIVE_NOTE_KINDS] @ probs_s2
    assert p_s2_k[3] == 0.0  # hold_end illegal when free

    # 1. Exact agreement (p_s2a == p_s2 over legal kinds) produces zero shift (no double-counting).
    p_agree = np.array([p_s2_k[0], p_s2_k[1], p_s2_k[2], 1e-6], dtype=np.float64)
    p_agree /= np.sum(p_agree)
    post_agree = np.concatenate(
        [np.log(p_agree), np.array([0.0], dtype=np.float64)]
    ).astype(np.float32)[None, :]
    pooled_same = sampling.apply_s2a_kind_marginal_pool(
        raw, post_agree, 0, weight=0.6, valid_mask=legal
    )
    np.testing.assert_allclose(pooled_same[legal], raw[legal], atol=1e-5)

    # 2. Geometric interpolation matches exact p_s2**(1-w) * p_s2a**w and preserves within-kind ratios.
    p_s2a = np.array([0.50, 0.15, 0.30, 0.05], dtype=np.float64)
    post = np.concatenate([np.log(p_s2a), np.array([1.2], dtype=np.float64)]).astype(
        np.float32
    )[None, :]
    w = 0.5
    pooled = sampling.apply_s2a_kind_marginal_pool(
        raw, post, 0, weight=w, valid_mask=legal, clamp=10.0
    )
    probs_new = np.zeros_like(raw, dtype=np.float64)
    pl = pooled[legal].astype(np.float64)
    pl -= np.max(pl)
    lp = np.exp(pl)
    lp /= np.sum(lp)
    probs_new[legal] = lp
    p_new_k = sampling.NOTE_KIND_MASK_MAT[: s2_const.N_ACTIVE_NOTE_KINDS] @ probs_new

    p_s2_ren = p_s2_k[:3] / np.sum(p_s2_k[:3])
    p_s2a_ren = p_s2a[:3] / np.sum(p_s2a[:3])
    expected = (p_s2_ren ** (1.0 - w)) * (p_s2a_ren**w)
    expected /= np.sum(expected)
    np.testing.assert_allclose(p_new_k[:3], expected, atol=1e-5)

    # Within single-tap kind, relative arrow-panel probabilities must be unchanged.
    tap_idx = np.flatnonzero((s2_const.ARROW_TO_NOTE_KIND == 0) & legal)
    np.testing.assert_allclose(
        probs_new[tap_idx] / np.sum(probs_new[tap_idx]),
        probs_s2[tap_idx] / np.sum(probs_s2[tap_idx]),
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="s2a_kind_pool_weight"):
        sampling.validate_s2a_pool_weight(1.5)
    with pytest.raises(ValueError, match="s2a_kind_pool_weight"):
        sampling.validate_s2a_pool_weight(-0.1)

    # Edge cases in compute_s2a_logodds_kind_deltas / apply_s2a_logodds_kind_deltas /
    # apply_s2a_kind_marginal_pool for 100% branch coverage.
    post_nan = post.copy()
    post_nan[0, 0] = np.nan
    assert sampling.compute_s2a_logodds_kind_deltas(post_nan, 0, beta=0.5) is None
    d_diff = sampling.compute_s2a_logodds_kind_deltas(
        post, 0, beta=0.5, difficulty="challenge", per_diff_prior=True, clamp=0.0
    )
    assert d_diff is not None and d_diff.shape == (4,)
    np.testing.assert_array_equal(
        sampling.apply_s2a_logodds_kind_deltas(raw, None), raw
    )
    np.testing.assert_array_equal(
        sampling.apply_s2a_logodds_kind_deltas(raw, np.array([1.0, 2.0])), raw
    )
    np.testing.assert_array_equal(
        sampling.apply_s2a_logodds_kind_deltas(raw, np.zeros(4, dtype=np.float32)), raw
    )
    np.testing.assert_array_equal(
        sampling.apply_s2a_kind_marginal_pool(raw, None, 0, weight=0.5), raw
    )
    np.testing.assert_array_equal(
        sampling.apply_s2a_kind_marginal_pool(raw, post_nan, 0, weight=0.5), raw
    )
    all_false_mask = np.zeros_like(legal, dtype=bool)
    np.testing.assert_array_equal(
        sampling.apply_s2a_kind_marginal_pool(
            raw, post, 0, weight=0.5, valid_mask=all_false_mask
        ),
        raw,
    )
    single_kind_mask = np.zeros_like(legal, dtype=bool)
    single_kind_mask[1] = True  # only single tap legal (< 2 active kinds)
    np.testing.assert_array_equal(
        sampling.apply_s2a_kind_marginal_pool(
            raw, post, 0, weight=0.5, valid_mask=single_kind_mask
        ),
        raw,
    )
    pooled_unclamped = sampling.apply_s2a_kind_marginal_pool(
        raw, post, 0, weight=0.5, valid_mask=legal, clamp=0.0
    )
    assert pooled_unclamped.shape == raw.shape


def test_apply_s2a_kind_marginal_pool_linear_vs_geo_and_batched_parity() -> None:
    import types  # noqa: PLC0415

    from stepcovnet.stage2 import constants as s2_const  # noqa: PLC0415
    from stepcovnet.stage2 import hold_state  # noqa: PLC0415
    from stepcovnet.stage2.evaluation import (  # noqa: PLC0415
        sampling,
        sampling_batch_scoring,
        sampling_batch_state,
    )

    rng = np.random.default_rng(123)
    # Build logits where Stage-2 puts ~0.95 on tap, ~0.01 on jump, ~0.04 on hold_start
    raw = rng.normal(scale=0.1, size=(s2_const.N_ARROW_CLASSES,)).astype(np.float32)
    holding = np.zeros((s2_const.N_PANELS,), dtype=np.float32)
    legal = hold_state.valid_action_mask(holding, is_last_step=False)
    for c in np.flatnonzero(legal):
        k = int(s2_const.ARROW_TO_NOTE_KIND[c])
        if k == 0:
            raw[c] += 2.0
        elif k == 1:
            raw[c] -= 3.2
        elif k == 2:
            raw[c] -= 1.6

    # Measure exact Stage-2 legal marginals
    pl_0 = np.where(legal, raw.astype(np.float64), -np.inf)
    pl_0 -= np.max(pl_0[legal])
    probs_s2 = np.exp(pl_0)
    probs_s2[~legal] = 0.0
    probs_s2 /= np.sum(probs_s2)
    p_s2_k = sampling.NOTE_KIND_MASK_MAT[: s2_const.N_ACTIVE_NOTE_KINDS] @ probs_s2
    assert p_s2_k[1] < 0.05  # minority jump
    assert p_s2_k[3] == 0.0  # hold_end is illegal

    # Stage-2A strongly favors jump (0.45) and hold_start (0.20), plus nonzero illegal hold_end (0.10)
    p_s2a = np.array([0.25, 0.45, 0.20, 0.10], dtype=np.float64)
    post = np.concatenate([np.log(p_s2a), np.array([0.5], dtype=np.float64)]).astype(
        np.float32
    )[None, :]
    w = 0.5

    def _kind_probs(logits_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.where(legal, logits_arr.astype(np.float64), -np.inf)
        p -= np.max(p[legal])
        ex = np.exp(p)
        ex[~legal] = 0.0
        ex /= np.sum(ex)
        return ex, sampling.NOTE_KIND_MASK_MAT[: s2_const.N_ACTIVE_NOTE_KINDS] @ ex

    # 1. Exact linear mixture over legal active kinds & within-kind preservation
    lin_logits = sampling.apply_s2a_kind_marginal_pool(
        raw, post, 0, weight=w, pool_mode="linear", valid_mask=legal, clamp=0.0
    )
    geo_logits = sampling.apply_s2a_kind_marginal_pool(
        raw, post, 0, weight=w, pool_mode="geo", valid_mask=legal, clamp=0.0
    )
    probs_lin, p_lin_k = _kind_probs(lin_logits)
    _, p_geo_k = _kind_probs(geo_logits)

    p_s2_ren = p_s2_k[:3] / np.sum(p_s2_k[:3])
    p_s2a_ren = p_s2a[:3] / np.sum(p_s2a[:3])
    expected_lin = (1.0 - w) * p_s2_ren + w * p_s2a_ren
    expected_lin /= np.sum(expected_lin)
    np.testing.assert_allclose(p_lin_k[:3], expected_lin, atol=1e-5)
    assert p_lin_k[3] == 0.0  # illegal hold_end stays strictly 0

    # 2. Minority jump class is strictly better preserved under linear than geo (AM-GM shrinkage)
    assert p_lin_k[1] > p_geo_k[1] + 0.05

    # 3. Within-kind arrow-panel distribution stays unchanged
    tap_idx = np.flatnonzero((s2_const.ARROW_TO_NOTE_KIND == 0) & legal)
    np.testing.assert_allclose(
        probs_lin[tap_idx] / np.sum(probs_lin[tap_idx]),
        probs_s2[tap_idx] / np.sum(probs_s2[tap_idx]),
        atol=1e-6,
    )

    # 4. Exact agreement yields zero shift; validation rejects bad mode
    p_agree = np.array([p_s2_k[0], p_s2_k[1], p_s2_k[2], 1e-6], dtype=np.float64)
    p_agree /= np.sum(p_agree)
    post_agree = np.concatenate(
        [np.log(p_agree), np.array([0.0], dtype=np.float64)]
    ).astype(np.float32)[None, :]
    lin_same = sampling.apply_s2a_kind_marginal_pool(
        raw, post_agree, 0, weight=0.7, pool_mode="LINEAR", valid_mask=legal
    )
    np.testing.assert_allclose(lin_same[legal], raw[legal], atol=1e-5)
    with pytest.raises(ValueError, match="s2a_kind_pool_mode"):
        sampling.validate_s2a_pool_mode("harmonic")
    with pytest.raises(ValueError, match="s2a_kind_pool_weight"):
        sampling.apply_s2a_kind_marginal_pool(raw, post, 0, weight=1.5)
    with pytest.raises(ValueError, match="s2a_kind_pool_weight"):
        sampling.apply_s2a_kind_marginal_pool(raw, post, 0, weight=-0.1)

    # 5. Single vs batched parity across ["linear", "geo"]
    chart_dummy = types.SimpleNamespace(
        beats=np.array([0.0], dtype=np.float64),
        times_sec=np.array([0.0], dtype=np.float64),
        delta_beat_next=np.array([1.0], dtype=np.float64),
        s1_hold_start_probs=None,
        s1_hold_end_probs=None,
        s1_jump_probs=None,
        stage2a_posteriors=post,
        difficulty="hard",
    )
    ref_lin = sampling.score_step_logits(
        raw,
        generated=[],
        holding=holding,
        is_last_step=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        s2a_posteriors=post,
        s2a_kind_pool_weight=w,
        s2a_kind_pool_mode="linear",
        precomputed_legal_mask=legal,
    )
    ref_geo = sampling.score_step_logits(
        raw,
        generated=[],
        holding=holding,
        is_last_step=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        s2a_posteriors=post,
        s2a_kind_pool_weight=w,
        s2a_kind_pool_mode="geo",
        precomputed_legal_mask=legal,
    )
    batched_out = sampling_batch_scoring.score_step_logits_batched(
        np.stack([raw, raw], axis=0),
        row_indices=np.array([0, 1], dtype=np.int64),
        ref_charts=[chart_dummy, chart_dummy],  # type: ignore[list-item]
        t=0,
        rate_ctrls=[None, None],
        generated_lists=[[], []],
        holding_mat=np.stack([holding, holding], axis=0),
        is_last_arr=np.array([False, False], dtype=bool),
        foot_states=[hold_state.FootStanceState(), hold_state.FootStanceState()],
        legal_np=np.stack([legal, legal], axis=0),
        crossed_full_np=None,
        hold_start_bias=np.zeros((2,), dtype=np.float64),
        enforce_validity=True,
        repetition_penalty_base=np.ones((2,), dtype=np.float64),
        hold_chain_penalty=np.zeros((2,), dtype=np.float64),
        crossover_penalty=np.zeros((2,), dtype=np.float64),
        doublestep_penalty=np.zeros((2,), dtype=np.float64),
        s1_hold_prior_alpha=np.zeros((2,), dtype=np.float64),
        s1_hold_prior_center=np.full((2,), 0.25, dtype=np.float64),
        s1_hold_prior_jump_guard=["none", "none"],
        s1_hold_end_alpha=np.zeros((2,), dtype=np.float64),
        s1_hold_end_center=np.full((2,), 0.68, dtype=np.float64),
        s2a_kind_pool_weight=np.array([w, w], dtype=np.float64),
        s2a_kind_pool_mode=["linear", "geo"],
        tracker=sampling_batch_state.BatchStepTracker(2),
    )
    np.testing.assert_allclose(batched_out[0], ref_lin, atol=1e-5)
    np.testing.assert_allclose(batched_out[1], ref_geo, atol=1e-5)


def test_predict_chart_kind_posteriors_and_gt_chart_all_branches(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(ValueError, match="log_p_kind length"):
        kp.pack_stage2a_posteriors(
            np.zeros((2, 4), dtype=np.float32), np.zeros((3,), dtype=np.float32)
        )

    cfg_muq = kp.KindPlannerConfig(
        d_model=16,
        n_heads=4,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        use_stems48=False,
        muq_dim=32,
    )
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
    ckpt_muq = tmp_path / "gt_muq.pt"
    ckpt_st = tmp_path / "gt_stems.pt"
    torch.save(
        {
            "model_state_dict": kp.BidirectionalNoteKindPlanner(cfg_muq).state_dict(),
            "model_cfg": dataclasses.asdict(cfg_muq),
        },
        ckpt_muq,
    )
    torch.save(
        {
            "model_state_dict": kp.BidirectionalNoteKindPlanner(cfg_st).state_dict(),
            "model_cfg": dataclasses.asdict(cfg_st),
        },
        ckpt_st,
    )

    audio = tmp_path / "gt_song.ogg"
    audio.write_bytes(b"")
    muq = np.zeros((200, 16), dtype=np.float16)
    stems = np.zeros((8, 48, kpf.STEMS48_44K_DIM), dtype=np.float16)
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
        bpm=120.0,
        tracker="beat_this",
    )
    times = np.array([0.5, 1.0, 1.5], dtype=np.float64)
    beats = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    # Missing .muq.npy raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Missing .muq.npy"):
        kp.predict_chart_kind_posteriors_for_gt_chart(
            ckpt_muq,
            times_sec=times,
            beats=beats,
            bpm=120.0,
            audio_path=audio,
            difficulty="hard",
            meter=10,
            target_density=2.0,
            device="cpu",
        )
    np.save(tmp_path / "gt_song.muq.npy", muq)

    # Empty times_sec returns (0, 5)
    empty_post = kp.predict_chart_kind_posteriors_for_gt_chart(
        ckpt_muq,
        times_sec=np.zeros((0,), dtype=np.float64),
        beats=np.zeros((0,), dtype=np.float64),
        bpm=120.0,
        audio_path=audio,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
    )
    assert empty_post.shape == (0, kp.STAGE2A_POSTERIOR_DIM)

    # predict_chart_kind_posteriors wrapper + GT preloaded 2D/3D song_muq
    p_wrap = kp.predict_chart_kind_posteriors(
        ckpt_muq,
        times_sec=times,
        beat_grid=grid,
        audio_path=audio,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
    )
    p_gt_2d = kp.predict_chart_kind_posteriors_for_gt_chart(
        ckpt_muq,
        times_sec=times,
        beats=beats,
        bpm=120.0,
        audio_path=audio,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
        song_muq=muq,
    )
    p_gt_3d = kp.predict_chart_kind_posteriors_for_gt_chart(
        ckpt_muq,
        times_sec=times,
        beats=beats,
        bpm=120.0,
        audio_path=audio,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
        song_muq=np.stack([muq, muq], axis=1),
    )
    assert p_wrap.shape == (3, kp.STAGE2A_POSTERIOR_DIM)
    np.testing.assert_allclose(p_gt_2d, p_gt_3d, atol=1e-5)

    # use_stems48 missing sidecar -> FileNotFoundError; bad explicit shape -> ValueError; present -> ok
    with pytest.raises(FileNotFoundError, match="Missing .stems48_44k.npy"):
        kp.predict_chart_kind_posteriors_for_gt_chart(
            ckpt_st,
            times_sec=times,
            beats=beats,
            bpm=120.0,
            audio_path=audio,
            difficulty="hard",
            meter=10,
            target_density=2.0,
            device="cpu",
        )
    with pytest.raises(ValueError, match="stems48 shape"):
        kp.predict_chart_kind_posteriors_for_gt_chart(
            ckpt_st,
            times_sec=times,
            beats=beats,
            bpm=120.0,
            audio_path=audio,
            difficulty="hard",
            meter=10,
            target_density=2.0,
            device="cpu",
            stems48=np.zeros((8, 12, 4), dtype=np.float16),
        )
    np.save(tmp_path / "gt_song.stems48_44k.npy", stems)
    p_gt_st = kp.predict_chart_kind_posteriors_for_gt_chart(
        ckpt_st,
        times_sec=times,
        beats=beats,
        bpm=120.0,
        audio_path=audio,
        difficulty="hard",
        meter=10,
        target_density=2.0,
        device="cpu",
    )
    assert p_gt_st.shape == (3, kp.STAGE2A_POSTERIOR_DIM)
    # Second call exercises _PLANNER_USES_STEMS48_CACHE hit.
    assert kp.kind_planner_requires_stems48(ckpt_st) is True
    assert kp.kind_planner_requires_stems48(ckpt_st) is True


def test_predict_charts_kind_priors_and_posteriors_batched_matches_per_chart(
    tmp_path: pathlib.Path,
) -> None:
    """Batched Stage-2A inference matches per-chart inference across mixed lengths & empty charts."""
    from stepcovnet import beat_tracking
    from stepcovnet.stage2.kind_planner import batch as kpb

    audio = tmp_path / "batch_song.ogg"
    audio.write_bytes(b"")
    rng = np.random.default_rng(7)
    muq = rng.normal(0.0, 0.5, size=(400, kp.features.MUQ_DIM)).astype(np.float16)
    np.save(tmp_path / "batch_song.muq.npy", muq)

    cfg = kp.KindPlannerConfig(d_model=32, n_heads=4, n_layers=2, use_stems48=False)
    model = kp.BidirectionalNoteKindPlanner(cfg).eval()
    ckpt = tmp_path / "batch_kp.pt"
    torch.save(
        {"model_cfg": dataclasses.asdict(cfg), "model_state_dict": model.state_dict()},
        ckpt,
    )
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    chart_inputs = [
        kpb.KindPlannerChartInput(
            times_sec=np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64),
            beat_grid=grid,
            audio_path=audio,
            difficulty="challenge",
            meter=12,
            target_density=3.0,
            song_muq=None,
        ),
        kpb.KindPlannerChartInput(
            times_sec=np.zeros((0,), dtype=np.float64),
            beat_grid=grid,
            audio_path=audio,
            difficulty="easy",
            meter=4,
            target_density=1.0,
            song_muq=muq,
        ),
        kpb.KindPlannerChartInput(
            times_sec=np.array([0.5, 1.5], dtype=np.float64),
            beat_grid=grid,
            audio_path=audio,
            difficulty="hard",
            meter=9,
            target_density=2.0,
            song_muq=np.stack([muq, muq], axis=1),
        ),
        kpb.KindPlannerChartInput(
            times_sec=np.array([1.0, 2.0, 2.5], dtype=np.float64),
            beat_grid=grid,
            audio_path=audio,
            difficulty="medium",
            meter=6,
            target_density=1.5,
            song_muq=None,
        ),
    ]
    batched = kpb.predict_charts_kind_priors_and_posteriors_batched(
        ckpt, chart_inputs, device="cpu", batch_size=2
    )
    assert len(batched) == len(chart_inputs)
    for inp, (b_hs, b_he, b_jmp, b_post) in zip(chart_inputs, batched, strict=True):
        s_hs, s_he, s_jmp, s_post = kp.predict_chart_kind_priors_and_posteriors(
            ckpt,
            times_sec=inp.times_sec,
            beat_grid=inp.beat_grid,
            audio_path=inp.audio_path,
            difficulty=inp.difficulty,
            meter=inp.meter,
            target_density=inp.target_density,
            device="cpu",
            song_muq=inp.song_muq,
        )
        np.testing.assert_allclose(b_hs, s_hs, atol=1e-5)
        np.testing.assert_allclose(b_he, s_he, atol=1e-5)
        np.testing.assert_allclose(b_jmp, s_jmp, atol=1e-5)
        np.testing.assert_allclose(b_post, s_post, atol=1e-5)

    # Empty list and all-empty items short-circuit without loading checkpoint.
    from unittest import mock

    with mock.patch.object(
        kp,
        "load_kind_planner",
        side_effect=AssertionError("should not load"),
        autospec=True,
    ):
        assert (
            kpb.predict_charts_kind_priors_and_posteriors_batched(
                ckpt, [], device="cpu"
            )
            == []
        )
        all_empty = kpb.predict_charts_kind_priors_and_posteriors_batched(
            ckpt,
            [
                kpb.KindPlannerChartInput(
                    times_sec=np.zeros((0,), dtype=np.float64),
                    beat_grid=grid,
                    audio_path=audio,
                    difficulty="easy",
                    meter=3,
                    target_density=0.5,
                )
            ],
            device="cpu",
        )
        assert len(all_empty) == 1 and all_empty[0][3].shape == (
            0,
            kp.STAGE2A_POSTERIOR_DIM,
        )

    # Missing .muq.npy raises FileNotFoundError when song_muq is None.
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    missing_audio = empty_dir / "no_muq.ogg"
    missing_audio.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match=r"Missing \.muq\.npy"):
        kpb.predict_charts_kind_priors_and_posteriors_batched(
            ckpt,
            [
                kpb.KindPlannerChartInput(
                    times_sec=np.array([0.5, 1.0], dtype=np.float64),
                    beat_grid=grid,
                    audio_path=missing_audio,
                    difficulty="hard",
                    meter=8,
                    target_density=2.0,
                )
            ],
            device="cpu",
        )

    # Causal + stems48 batched equivalence and error guards.
    cfg_st = kp.KindPlannerConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        use_stems48=True,
        causal=True,
    )
    model_st = kp.BidirectionalNoteKindPlanner(cfg_st).eval()
    ckpt_st = tmp_path / "batch_kp_stems_causal.pt"
    torch.save(
        {
            "model_cfg": dataclasses.asdict(cfg_st),
            "model_state_dict": model_st.state_dict(),
        },
        ckpt_st,
    )
    stems = rng.normal(0.0, 0.5, size=(len(grid.beat_times), 48, 36)).astype(np.float16)
    st_inputs = [
        kpb.KindPlannerChartInput(
            times_sec=np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            beat_grid=grid,
            audio_path=audio,
            difficulty="challenge",
            meter=12,
            target_density=3.0,
            stems48=stems,
            song_muq=muq,
        ),
        kpb.KindPlannerChartInput(
            times_sec=np.array([0.5, 1.5], dtype=np.float64),
            beat_grid=grid,
            audio_path=audio,
            difficulty="hard",
            meter=9,
            target_density=2.0,
            stems48=stems,
            song_muq=muq,
        ),
    ]
    batched_st = kpb.predict_charts_kind_priors_and_posteriors_batched(
        ckpt_st, st_inputs, device="cpu", batch_size=2
    )
    for inp, (b_hs, b_he, b_jmp, b_post) in zip(st_inputs, batched_st, strict=True):
        s_hs, s_he, s_jmp, s_post = kp.predict_chart_kind_priors_and_posteriors(
            ckpt_st,
            times_sec=inp.times_sec,
            beat_grid=inp.beat_grid,
            audio_path=inp.audio_path,
            difficulty=inp.difficulty,
            meter=inp.meter,
            target_density=inp.target_density,
            device="cpu",
            stems48=inp.stems48,
            song_muq=inp.song_muq,
        )
        np.testing.assert_allclose(b_hs, s_hs, atol=1e-5)
        np.testing.assert_allclose(b_he, s_he, atol=1e-5)
        np.testing.assert_allclose(b_jmp, s_jmp, atol=1e-5)
        np.testing.assert_allclose(b_post, s_post, atol=1e-5)

    # Error guards for stems48=None, bad shape, and n_beats mismatch.
    with pytest.raises(ValueError, match="requires stems48"):
        kpb.predict_charts_kind_priors_and_posteriors_batched(
            ckpt_st,
            [dataclasses.replace(st_inputs[0], stems48=None)],
            device="cpu",
        )
    with pytest.raises(ValueError, match="Expected beat_grid-aligned stems48 shape"):
        kpb.predict_charts_kind_priors_and_posteriors_batched(
            ckpt_st,
            [
                dataclasses.replace(
                    st_inputs[0], stems48=np.zeros((8, 12, 4), dtype=np.float16)
                )
            ],
            device="cpu",
        )
    with pytest.raises(ValueError, match="does not match"):
        kpb.predict_charts_kind_priors_and_posteriors_batched(
            ckpt_st,
            [
                dataclasses.replace(
                    st_inputs[0],
                    stems48=np.zeros(
                        (len(grid.beat_times) + 2, 48, 36), dtype=np.float16
                    ),
                )
            ],
            device="cpu",
        )

    # BeatGrid with empty beat_times skips n_beats check cleanly.
    class _EmptyBeatTimesGrid:
        bpm = 120.0
        beat_times = np.zeros((0,), dtype=np.float64)

        def times_to_beats(self, times: np.ndarray) -> np.ndarray:
            return np.asarray(times, dtype=np.float64) * 2.0

    res_empty_bt = kpb.predict_charts_kind_priors_and_posteriors_batched(
        ckpt_st,
        [dataclasses.replace(st_inputs[0], beat_grid=_EmptyBeatTimesGrid())],
        device="cpu",
    )
    assert len(res_empty_bt) == 1 and res_empty_bt[0][3].shape == (
        4,
        kp.STAGE2A_POSTERIOR_DIM,
    )


def test_release_cached_kind_planners_clears_cache(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    from stepcovnet.stage2.kind_planner import model as kp_model

    kp.release_cached_kind_planners()
    try:
        assert kp.release_cached_kind_planners() == 0
        cfg = kp.KindPlannerConfig(
            d_model=16, n_heads=4, n_layers=1, ffn_mult=2, conv_kernel=3, muq_dim=16
        )
        model = kp.BidirectionalNoteKindPlanner(cfg).eval()
        ckpt = tmp_path / "planner_rel.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_cfg": dataclasses.asdict(cfg),
            },
            ckpt,
        )
        loaded = kp.load_kind_planner(ckpt, device="cpu")
        assert loaded is kp.load_kind_planner(ckpt, device="cpu")
        assert kp.release_cached_kind_planners() == 1
        assert len(kp_model._PLANNER_CACHE) == 0
        assert kp.release_cached_kind_planners() == 0
        reloaded = kp.load_kind_planner(ckpt, device="cpu")
        assert reloaded is not loaded
        assert kp.release_cached_kind_planners() == 1

        # Verify cuda / cuda:0 canonicalization and non-mutating cache release + empty_cache.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        assert kp_model._canonical_planner_device_key(torch.device("cuda")) == "cuda:0"
        assert (
            kp_model._canonical_planner_device_key(torch.device("cuda:0")) == "cuda:0"
        )
        to_calls: list[str] = []
        empty_calls: list[int] = []
        scoped_devs: list[torch.device] = []
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))

        class _FakeCudaDeviceCtx:
            def __init__(self, dev: torch.device) -> None:
                self._dev = dev

            def __enter__(self) -> None:
                scoped_devs.append(self._dev)

            def __exit__(self, *_a: object) -> None:
                return None

        monkeypatch.setattr(torch.cuda, "device", _FakeCudaDeviceCtx)

        class _FakeCudaPlanner:
            def to(self, dev: str) -> _FakeCudaPlanner:
                to_calls.append(str(dev))
                return self

        kp_model._PLANNER_CACHE[(str(ckpt.resolve()), "cuda")] = _FakeCudaPlanner()  # type: ignore[assignment]
        kp_model._PLANNER_CACHE[(str(ckpt.resolve()) + "#a", "cuda:0")] = (
            _FakeCudaPlanner()
        )  # type: ignore[assignment]
        kp_model._PLANNER_CACHE[(str(ckpt.resolve()) + "#b", "cuda:0")] = (
            _FakeCudaPlanner()
        )  # type: ignore[assignment]
        assert kp.release_cached_kind_planners() == 3
        assert len(kp_model._PLANNER_CACHE) == 0
        # Must NOT mutate cached module in-place (prevents concurrent HTTP unload race).
        assert to_calls == []
        assert scoped_devs == [torch.device("cuda:0")]
        assert empty_calls == [1, 1]

        # When CUDA is unavailable, release still drops cached cuda entries without empty_cache.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        kp_model._PLANNER_CACHE[(str(ckpt.resolve()) + "#nocuda", "cuda:0")] = (
            _FakeCudaPlanner()
        )  # type: ignore[assignment]
        assert kp.release_cached_kind_planners() == 1
        assert empty_calls == [1, 1]
    finally:
        kp.release_cached_kind_planners()


def test_additive_float_sdpa_bias_parity_and_all_padded_rows() -> None:
    # Verify additive 0/-inf bias (SM 7.5 CUTLASS mem_efficient_sdp) matches bool mask
    # under fp32 and bf16 autocast (fwd+bwd) and keeps all-padded rows finite.
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    for causal in (False, True):
        torch.manual_seed(17 + int(causal))
        cfg = kp.KindPlannerConfig(
            d_model=32,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            conv_kernel=5,
            dropout=0.0,
            audio_dropout=0.0,
            use_stems48=True,
            use_chart_rate_head=True,
            causal=causal,
            muq_dim=24,
            stems_dim=30,
        )
        m_add = kp.BidirectionalNoteKindPlanner(cfg).train()
        m_bool = kp.BidirectionalNoteKindPlanner(cfg).train()
        m_bool.load_state_dict(m_add.state_dict())

        rhythm = torch.randn(2, 12, cfg.rhythm_dim)
        muq = torch.randn(2, 12, cfg.muq_dim)
        stems = torch.randn(2, 12, cfg.stems_dim)
        # Row 1 has all-padded steps to confirm no NaNs in softmax/backward.
        valid = torch.ones(2, 12, dtype=torch.bool)
        valid[0, 9:] = False
        valid[1, :] = False

        seen_masks: list[tuple[torch.Tensor | None, torch.dtype]] = []

        def _spy_sdpa(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
            _log: list[tuple[torch.Tensor | None, torch.dtype]] = seen_masks,
            **kw: object,
        ) -> torch.Tensor:
            _log.append((attn_mask, q.dtype))
            return orig_sdpa(q, k, v, attn_mask=attn_mask, **kw)  # type: ignore[arg-type]

        def _bool_ref_sdpa(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
            **kw: object,
        ) -> torch.Tensor:
            # Convert additive float bias back to bool mask for exact parity reference.
            b_mask = (attn_mask == 0.0) if attn_mask is not None else None
            return orig_sdpa(q, k, v, attn_mask=b_mask, **kw)  # type: ignore[arg-type]

        # 1. FP32 exact forward + backward parity.
        m_add.zero_grad(set_to_none=True)
        with mock.patch.object(
            torch.nn.functional,
            "scaled_dot_product_attention",
            side_effect=_spy_sdpa,
            autospec=True,
        ):
            out_add = m_add(rhythm, muq, valid_mask=valid, stems=stems)
        loss_add = sum(
            val[valid].sum() if val.ndim == 3 else val.sum() for val in out_add.values()
        )
        assert isinstance(loss_add, torch.Tensor)
        loss_add.backward()

        assert len(seen_masks) == cfg.n_layers
        for mask_t, q_dt in seen_masks:
            assert mask_t is not None
            assert mask_t.is_floating_point()
            assert mask_t.dtype == q_dt == torch.float32
            assert mask_t.shape == ((2, 1, 12, 12) if causal else (2, 1, 1, 12))

        m_bool.zero_grad(set_to_none=True)
        with mock.patch.object(
            torch.nn.functional,
            "scaled_dot_product_attention",
            side_effect=_bool_ref_sdpa,
            autospec=True,
        ):
            out_bool = m_bool(rhythm, muq, valid_mask=valid, stems=stems)
        loss_bool = sum(
            val[valid].sum() if val.ndim == 3 else val.sum()
            for val in out_bool.values()
        )
        assert isinstance(loss_bool, torch.Tensor)
        loss_bool.backward()

        for key in out_add:
            assert torch.isfinite(out_add[key]).all(), key
            assert float((out_add[key] - out_bool[key]).abs().max().item()) < 1e-6, key
        for (name, p_a), (_, p_b) in zip(
            m_add.named_parameters(), m_bool.named_parameters(), strict=True
        ):
            assert p_a.grad is not None and p_b.grad is not None, name
            assert torch.isfinite(p_a.grad).all(), name
            assert float((p_a.grad - p_b.grad).abs().max().item()) < 1e-5, name

        # 2. BF16 autocast: float32 residual/mask aligns to bf16 q.dtype before SDPA.
        bf16_masks: list[tuple[torch.Tensor | None, torch.dtype]] = []

        def _spy_bf16_sdpa(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
            _log: list[tuple[torch.Tensor | None, torch.dtype]] = bf16_masks,
            **kw: object,
        ) -> torch.Tensor:
            _log.append((attn_mask, q.dtype))
            return orig_sdpa(q, k, v, attn_mask=attn_mask, **kw)  # type: ignore[arg-type]

        m_add.zero_grad(set_to_none=True)
        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            mock.patch.object(
                torch.nn.functional,
                "scaled_dot_product_attention",
                side_effect=_spy_bf16_sdpa,
                autospec=True,
            ),
        ):
            out_bf16 = m_add(rhythm, muq, valid_mask=valid, stems=stems)
        loss_bf16 = sum(
            val[valid].float().sum() if val.ndim == 3 else val.float().sum()
            for val in out_bf16.values()
        )
        assert isinstance(loss_bf16, torch.Tensor)
        loss_bf16.backward()

        assert len(bf16_masks) == cfg.n_layers
        for mask_t, q_dt in bf16_masks:
            assert mask_t is not None
            assert mask_t.is_floating_point()
            assert mask_t.dtype == q_dt
        for key, val in out_bf16.items():
            assert torch.isfinite(val.float()).all(), key
        for name, param in m_add.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), name

        # 3. Direct block call with fp32 mask + bf16 autocast aligns mask dtype to q.dtype.
        aligned_masks: list[tuple[torch.Tensor | None, torch.dtype]] = []

        def _spy_align_sdpa(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
            _log: list[tuple[torch.Tensor | None, torch.dtype]] = aligned_masks,
            **kw: object,
        ) -> torch.Tensor:
            _log.append((attn_mask, q.dtype))
            return orig_sdpa(q, k, v, attn_mask=attn_mask, **kw)  # type: ignore[arg-type]

        x_fp32 = torch.randn(2, 12, cfg.d_model, requires_grad=True)
        mask_fp32 = torch.zeros((2, 1, 1, 12), dtype=torch.float32)
        mask_fp32[0, :, :, 9:] = float("-inf")
        cos_f, sin_f = m_add.rope(12, x_fp32.device, torch.float32)
        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            mock.patch.object(
                torch.nn.functional,
                "scaled_dot_product_attention",
                side_effect=_spy_align_sdpa,
                autospec=True,
            ),
        ):
            y_align = m_add.blocks[0](
                x_fp32,
                valid_mask=valid.float(),
                attn_mask=mask_fp32,
                cos=cos_f,
                sin=sin_f,
            )
            y_align.float().sum().backward()
        assert len(aligned_masks) == 1
        assert aligned_masks[0][0] is not None
        assert aligned_masks[0][0].dtype == aligned_masks[0][1] == torch.bfloat16
        assert torch.isfinite(y_align.float()).all()
        assert x_fp32.grad is not None and torch.isfinite(x_fp32.grad).all()
