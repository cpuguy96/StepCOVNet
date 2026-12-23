from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import (
    eval_cli,
    eval_cli_helpers,
    stage1_cache,
    stage_helpers,
    types,
)
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import (
    audio_cache,
    ensemble,
    phrase_consistency,
    predict_audio,
    predict_mert,
)


def test_validate_s1_phrase_consistency_bounds() -> None:
    assert phrase_consistency.DEFAULT_PHRASE_LAGS == (4, 8, 16)
    assert phrase_consistency.validate_s1_phrase_consistency(0.0, 0.85) == (0.0, 0.85)
    assert phrase_consistency.validate_s1_phrase_consistency(1.0, 1.0) == (1.0, 1.0)
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="s1_phrase_consistency_alpha"):
            phrase_consistency.validate_s1_phrase_consistency(bad)
        with pytest.raises(ValueError, match="s1_phrase_consistency_sim_threshold"):
            phrase_consistency.validate_s1_phrase_consistency(0.2, bad)


def test_apply_phrase_consistency_noop_and_validation() -> None:
    probs = np.full((32, 4), 0.25, dtype=np.float32)
    feats = np.ones((32, 2, 3), dtype=np.float32)
    # Disabled alpha or None features returns exact input object.
    assert (
        phrase_consistency.apply_phrase_consistency_to_slot_probs(
            probs, feats, alpha=0.0
        )
        is probs
    )
    assert (
        phrase_consistency.apply_phrase_consistency_to_slot_probs(
            probs, None, alpha=0.25
        )
        is probs
    )
    empty_p = np.zeros((0, 4), dtype=np.float32)
    assert (
        phrase_consistency.apply_phrase_consistency_to_slot_probs(
            empty_p, np.zeros((0, 3), dtype=np.float32), alpha=0.2
        )
        is empty_p
    )
    with pytest.raises(ValueError, match="2D"):
        phrase_consistency.apply_phrase_consistency_to_slot_probs(
            np.zeros((4,), dtype=np.float32),
            np.zeros((4, 3), dtype=np.float32),
            alpha=0.2,
        )
    with pytest.raises(ValueError, match="beat count"):
        phrase_consistency.apply_phrase_consistency_to_slot_probs(
            probs, np.ones((16, 3), dtype=np.float32), alpha=0.2
        )


def test_apply_phrase_consistency_pools_only_matching_repeating_lags() -> None:
    rng = np.random.default_rng(7)
    n_beats = 48
    feats = rng.normal(size=(n_beats, 2, 8)).astype(np.float32)
    # Make beats 16..19 acoustically repeat beats 0..3 (sim == 1.0).
    feats[16:20] = feats[0:4]
    # Zero vector, NaN, and ±inf rows must never match or emit warnings.
    feats[32] = 0.0
    feats[33] = float("inf")
    feats[34] = float("nan")
    feats[16] = feats[0]

    probs = np.full((n_beats, 4), 0.2, dtype=np.float32)
    probs[0:4, 0] = 0.9  # strong past repeated phrase
    probs[5, 0] = 0.0  # unmatched exact 0.0 must stay bit-exact 0.0
    probs[5, 1] = 1.0  # unmatched exact 1.0 must stay bit-exact 1.0
    probs[31, 0] = float("nan")  # NaN in non-matching lag must not poison beat 47

    out = phrase_consistency.apply_phrase_consistency_to_slot_probs(
        probs,
        feats,
        alpha=0.5,
        sim_threshold=0.85,
        lags=(0, 16, 32, 64),
    )
    assert out.dtype == np.float32
    # Beats 16..19 get pulled upward toward logit(0.9) from logit(0.2).
    assert np.all(out[16:20, 0] > 0.5)
    # Unmatched beats stay bit-exact unchanged (including exact 0.0 and 1.0).
    assert out[5, 0] == 0.0
    assert out[5, 1] == 1.0
    assert np.isfinite(out[47, 0])
    assert np.allclose(out[4:16], probs[4:16], atol=0.0)
    assert np.allclose(out[32], probs[32], atol=0.0)

    # Impossible threshold -> no matches -> returns original object unchanged.
    no_match = phrase_consistency.apply_phrase_consistency_to_slot_probs(
        np.full((8, 4), 0.3, dtype=np.float32),
        rng.normal(size=(8, 4)).astype(np.float32),
        alpha=0.4,
        sim_threshold=0.999,
        lags=(16, 32, 64),
    )
    assert no_match.shape == (8, 4)

    # Default lags (4, 8, 16) beats match 1-bar (L=4) repeating motif immediately.
    f_bar = rng.normal(size=(12, 2, 4)).astype(np.float32)
    f_bar[4:8] = f_bar[0:4]
    p_bar = np.full((12, 4), 0.2, dtype=np.float32)
    p_bar[0:4, 0] = 0.9
    out_bar = phrase_consistency.apply_phrase_consistency_to_slot_probs(
        p_bar, f_bar, alpha=0.5, sim_threshold=0.85
    )
    assert np.all(out_bar[4:8, 0] > 0.5)
    assert np.allclose(out_bar[0:4], p_bar[0:4], atol=0.0)


def test_phrase_consistency_wired_in_e2e_eval_and_cache() -> None:
    parser = eval_cli.build_parser()
    args = parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--onset_model_path",
            "s1.pt",
            "--arrow_model_path",
            "s2.pt",
            "--s1_phrase_consistency_alpha",
            "0.25",
            "--s1_phrase_consistency_sim_threshold",
            "0.90",
        ]
    )
    assert args.s1_phrase_consistency_alpha == 0.25
    assert args.s1_phrase_consistency_sim_threshold == 0.90

    # Fingerprint isolation: default returns base unchanged; non-zero changes hash.
    base_fp = "base_fp_123"
    assert stage1_cache.extend_onset_fingerprint(base_fp) == base_fp
    alt_fp = stage1_cache.extend_onset_fingerprint(
        base_fp,
        s1_phrase_consistency_alpha=0.25,
        s1_phrase_consistency_sim_threshold=0.90,
    )
    assert alt_fp != base_fp

    fp0 = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=["s1.pt"],
        onset_weights=None,
        onset_hold_weights=None,
        onset_jump_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
    )
    fp1 = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=["s1.pt"],
        onset_weights=None,
        onset_hold_weights=None,
        onset_jump_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_phrase_consistency_alpha=0.25,
        s1_phrase_consistency_sim_threshold=0.90,
    )
    assert fp0 != fp1

    cfg = types.E2eDecodingConfig(
        s1_phrase_consistency_alpha=0.25,
        s1_phrase_consistency_sim_threshold=0.90,
    )
    eval_cli_helpers.validate_decoding_knobs(
        alpha=0.0,
        center=0.48,
        nk_temp=1.0,
        slot_gate=0.0,
        slot_gate_width=0.15,
        rate_control_bands="cp0_hihold2",
        s1_phrase_consistency_alpha=cfg.s1_phrase_consistency_alpha,
        s1_phrase_consistency_sim_threshold=cfg.s1_phrase_consistency_sim_threshold,
    )
    pack_kw: dict[str, object] = {}
    stage_helpers.append_s1_pack_kwargs(pack_kw, cfg)
    assert pack_kw["s1_phrase_consistency_alpha"] == 0.25
    assert pack_kw["s1_phrase_consistency_sim_threshold"] == 0.90

    # Forwarded through predict_itgpt_onsets_from_audio -> predict_itgpt_onsets_for_mert.
    fake_grid = beat_tracking.BeatGrid(
        beat_times=np.arange(16, dtype=np.float64) * 0.5,
        downbeat_times=np.arange(0, 16, 4, dtype=np.float64) * 0.5,
        bpm=120.0,
        tracker=beat_tracking.TRACKER_LIBROSA,
    )
    with (
        mock.patch.object(
            stage1_inference,
            "prepare_beat_ssl_for_onset_model",
            return_value=(np.ones((16, 4), dtype=np.float32), {}, {}),
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "extract_optional_spectral48",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "extract_optional_stems48",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            audio_cache,
            "extract_optional_spectral48_44k",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            audio_cache,
            "extract_optional_stems48_44k",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "extract_optional_struct_bar",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "extract_optional_beat_this_act",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_onsets_for_mert",
            return_value=np.array([0.0], dtype=np.float64),
            autospec=True,
        ) as spy_mert,
    ):
        predict_audio.predict_itgpt_onsets_from_audio(
            "song.ogg",
            mock.Mock(spec=[]),
            beat_grid=fake_grid,
            filter_silence=False,
            s1_phrase_consistency_alpha=0.25,
            s1_phrase_consistency_sim_threshold=0.90,
        )
    assert spy_mert.call_args.kwargs["s1_phrase_consistency_alpha"] == 0.25
    assert spy_mert.call_args.kwargs["s1_phrase_consistency_sim_threshold"] == 0.90

    # Exercise live phrase_consistency call sites (incl. n_beats=64, max_beats=32 truncation).
    n_beats = 64
    mert_arr = np.ones((n_beats, 2, 4), dtype=np.float32)
    probs_arr = np.full((32, 48), 0.2, dtype=np.float32)
    probs_arr[0:4, 0] = 0.9
    g64 = beat_tracking.BeatGrid(
        beat_times=np.arange(n_beats, dtype=np.float64) * 0.5,
        downbeat_times=np.arange(0, n_beats, 4, dtype=np.float64) * 0.5,
        bpm=120.0,
        tracker=beat_tracking.TRACKER_LIBROSA,
    )
    with (
        mock.patch.object(
            ensemble,
            "predict_member_presets",
            return_value=([probs_arr.copy()], None, None, None),
            autospec=True,
        ),
        mock.patch.object(
            phrase_consistency,
            "apply_phrase_consistency_to_slot_probs",
            wraps=phrase_consistency.apply_phrase_consistency_to_slot_probs,
            autospec=True,
        ) as spy_pc,
    ):
        predict_mert.predict_itgpt_onsets_for_mert(
            "song",
            mert_arr,
            g64,
            mock.Mock(spec=[]),
            difficulty="Challenge",
            target_density=2.0,
            meter=10,
            threshold=0.5,
            max_beats=32,
            device=torch.device("cpu"),
            s1_phrase_consistency_alpha=0.5,
            s1_phrase_consistency_sim_threshold=0.85,
        )
        assert spy_pc.call_count == 1
        assert spy_pc.call_args.args[1].shape[0] == 32
        spy_pc.reset_mock()
        with (
            mock.patch.object(
                stage1_inference,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert_arr, {}, {}),
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "extract_optional_stems48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                audio_cache,
                "extract_optional_spectral48_44k",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                audio_cache,
                "extract_optional_stems48_44k",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "extract_optional_struct_bar",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "extract_optional_beat_this_act",
                return_value=None,
                autospec=True,
            ),
        ):
            predict_audio.predict_itgpt_pack_from_audio(
                "song.ogg",
                mock.Mock(spec=[]),
                difficulties=(stage1_inference.DEFAULT_DIFFICULTY_PACK[0],),
                beat_grid=g64,
                max_beats=32,
                filter_silence=False,
                use_audio_density_prior=False,
                device="cpu",
                s1_phrase_consistency_alpha=0.5,
                s1_phrase_consistency_sim_threshold=0.85,
            )
        assert spy_pc.call_count == 1
        assert spy_pc.call_args.args[1].shape[0] == 32


def test_phrase_lags_isolate_stage1_cache_and_cli_fingerprints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_fp = "base_fp_lags"
    fp_default = stage1_cache.extend_onset_fingerprint(
        base_fp,
        s1_phrase_consistency_alpha=0.25,
        s1_phrase_consistency_sim_threshold=0.85,
    )
    fp_explicit_same = stage1_cache.extend_onset_fingerprint(
        base_fp,
        s1_phrase_consistency_alpha=0.25,
        s1_phrase_consistency_sim_threshold=0.85,
        s1_phrase_consistency_lags=(4, 8, 16),
    )
    fp_legacy_lags = stage1_cache.extend_onset_fingerprint(
        base_fp,
        s1_phrase_consistency_alpha=0.25,
        s1_phrase_consistency_sim_threshold=0.85,
        s1_phrase_consistency_lags=(16, 32, 64),
    )
    assert fp_default == fp_explicit_same
    assert fp_default != fp_legacy_lags

    cli_default = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=["s1.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_phrase_consistency_alpha=0.25,
        s1_phrase_consistency_sim_threshold=0.85,
    )
    cli_legacy = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=["s1.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_phrase_consistency_alpha=0.25,
        s1_phrase_consistency_sim_threshold=0.85,
        s1_phrase_consistency_lags=(16, 32, 64),
    )
    assert cli_default != cli_legacy

    # Changing DEFAULT_PHRASE_LAGS busts active phrase cache keys automatically,
    # while alpha == 0.0 remains bit-exact unchanged.
    cli_off_before = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=["s1.pt"],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
    )
    monkeypatch.setattr(phrase_consistency, "DEFAULT_PHRASE_LAGS", (16, 32, 64))
    assert (
        stage1_cache.extend_onset_fingerprint(
            base_fp,
            s1_phrase_consistency_alpha=0.25,
            s1_phrase_consistency_sim_threshold=0.85,
        )
        == fp_legacy_lags
    )
    assert (
        eval_cli_helpers.compute_onset_fingerprint(
            onset_paths=["s1.pt"],
            onset_weights=None,
            threshold=0.5,
            beat_tracker="auto",
            snap_beats=True,
            s1_phrase_consistency_alpha=0.25,
            s1_phrase_consistency_sim_threshold=0.85,
        )
        == cli_legacy
    )
    assert stage1_cache.extend_onset_fingerprint(base_fp) == base_fp
    assert (
        eval_cli_helpers.compute_onset_fingerprint(
            onset_paths=["s1.pt"],
            onset_weights=None,
            threshold=0.5,
            beat_tracker="auto",
            snap_beats=True,
        )
        == cli_off_before
    )

    cache_a = stage1_cache.E2eStage1Cache(
        None,
        onset_fingerprint=base_fp,
        s1_phrase_consistency_alpha=0.25,
        s1_phrase_consistency_lags=(4, 8, 16),
    )
    cache_b = stage1_cache.E2eStage1Cache(
        None,
        onset_fingerprint=base_fp,
        s1_phrase_consistency_alpha=0.25,
        s1_phrase_consistency_lags=(16, 32, 64),
    )
    assert cache_a.onset_fingerprint != cache_b.onset_fingerprint


def test_precomputed_lag_sims_parity_and_validation() -> None:
    rng = np.random.default_rng(19)
    n_beats = 24
    feats = rng.normal(size=(n_beats, 2, 6)).astype(np.float32)
    feats[4:8] = feats[0:4]
    feats[12] = 0.0
    feats[13] = float("nan")
    probs = np.full((n_beats, 8), 0.25, dtype=np.float32)
    probs[0:4, 0] = 0.90

    empty_sims, empty_valid = phrase_consistency.precompute_beat_lag_similarities(
        np.zeros((0, 4), dtype=np.float32)
    )
    assert empty_sims.shape == (0, 0) and empty_valid.shape == (0,)
    zero_lag_sims, zero_lag_valid = phrase_consistency.precompute_beat_lag_similarities(
        feats[:2], max_lag=0
    )
    assert zero_lag_sims.shape == (2, 0) and zero_lag_valid.shape == (2,)

    lag_sims, valid_row = phrase_consistency.precompute_beat_lag_similarities(
        feats, max_lag=16
    )
    direct = phrase_consistency.apply_phrase_consistency_to_slot_probs(
        probs, feats, alpha=0.35, sim_threshold=0.85, lags=(0, 4, 8, 16, 64)
    )
    cached = phrase_consistency.apply_phrase_consistency_from_lag_sims(
        probs,
        lag_sims,
        valid_row,
        alpha=0.35,
        sim_threshold=0.85,
        lags=(0, 4, 8, 16, 64),
    )
    assert np.allclose(direct, cached, atol=1e-6)

    # No-op & validation branches.
    assert (
        phrase_consistency.apply_phrase_consistency_from_lag_sims(
            probs, lag_sims, valid_row, alpha=0.0
        )
        is probs
    )
    assert (
        phrase_consistency.apply_phrase_consistency_from_lag_sims(
            probs, None, valid_row, alpha=0.3
        )
        is probs
    )
    empty_p = np.zeros((0, 4), dtype=np.float32)
    assert (
        phrase_consistency.apply_phrase_consistency_from_lag_sims(
            empty_p, empty_sims, empty_valid, alpha=0.3
        )
        is empty_p
    )
    assert (
        phrase_consistency.apply_phrase_consistency_from_lag_sims(
            probs, lag_sims, valid_row, alpha=0.3, sim_threshold=0.999999, lags=(8,)
        )
        is probs
    )
    with pytest.raises(ValueError, match="2D"):
        phrase_consistency.apply_phrase_consistency_from_lag_sims(
            np.zeros((4,), dtype=np.float32), lag_sims, valid_row, alpha=0.3
        )
    with pytest.raises(ValueError, match="lag_sims shape"):
        phrase_consistency.apply_phrase_consistency_from_lag_sims(
            probs, np.zeros((4, 2), dtype=np.float32), valid_row, alpha=0.3
        )
    with pytest.raises(ValueError, match="valid_row length"):
        phrase_consistency.apply_phrase_consistency_from_lag_sims(
            probs, lag_sims, np.ones((4,), dtype=bool), alpha=0.3
        )
    with pytest.raises(ValueError, match="exceeds precomputed lag_sims width"):
        phrase_consistency.apply_phrase_consistency_from_lag_sims(
            probs, lag_sims[:, :4], valid_row, alpha=0.3, lags=(4, 8)
        )

    # Multi-block banded SGEMM boundary parity (> 1024 beats).
    long_feats = rng.normal(size=(1050, 4)).astype(np.float32)
    long_feats[1020:1028] = long_feats[1012:1020]
    long_sims, long_valid = phrase_consistency.precompute_beat_lag_similarities(
        long_feats, max_lag=8
    )
    assert long_valid.all()
    assert np.allclose(long_sims[1020:1028, 7], 1.0, atol=1e-5)
    long_probs = np.full((1050, 4), 0.3, dtype=np.float32)
    long_probs[1012:1020, 0] = 0.9
    assert np.allclose(
        phrase_consistency.apply_phrase_consistency_to_slot_probs(
            long_probs, long_feats, alpha=0.3, sim_threshold=0.85, lags=(4, 8)
        ),
        phrase_consistency.apply_phrase_consistency_from_lag_sims(
            long_probs,
            long_sims,
            long_valid,
            alpha=0.3,
            sim_threshold=0.85,
            lags=(4, 8),
        ),
        atol=1e-6,
    )
