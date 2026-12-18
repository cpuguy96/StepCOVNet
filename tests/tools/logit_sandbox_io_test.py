from __future__ import annotations

import pathlib
import tempfile
import types

import numpy as np
import pytest
from scipy import special

from stepcovnet.stage2 import constants
from tools import logit_sandbox_io


@pytest.mark.parametrize(
    "bad_path",
    [
        "data/cute/training_index.json",
        "_tmp/logits_cache_sweet_arrows/m.npz",
        "experiments/e2e/eval_sweet3.json",
        "caches/mg_ood_val",
        "caches/blind_ood/file.npz",
        "data/ood_multigenre/index.json",
        "experiments/e2e/champion/eval_e2e_multigenre.json",
        "song_with_OOD_tag",
        "cute100",
        "ood198",
        "sweet_3",
        "mg_198",
        "sweetarrows",
        "mgood",
        "blind_mg",
        "blind_suite",
        "sweetArrows",
        "mgOod",
        "evalE2eMultigenre",
    ],
)
def test_ood_firewall_blocks_blind_paths(bad_path: str) -> None:
    with pytest.raises(logit_sandbox_io.OodFirewallError):
        logit_sandbox_io.assert_not_ood_path(bad_path, allow_outer_promotion_gate=False)
    logit_sandbox_io.assert_not_ood_path(bad_path, allow_outer_promotion_gate=True)


@pytest.mark.parametrize(
    "good_path",
    [
        "_tmp/logits_cache_228v_clean",
        "data/final_data/training_index.json",
        "songs/good_mood_groove",
        "experiments/e2e/champion/eval_e2e_allpad.json",
    ],
)
def test_ood_firewall_allows_clean_id_paths(good_path: str) -> None:
    logit_sandbox_io.assert_not_ood_path(good_path)


def test_to_canonical_log_probs_handles_all_formats() -> None:
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(12, 8)).astype(np.float32)
    lp_expected = special.log_softmax(raw, axis=-1).astype(np.float32)
    probs = np.exp(lp_expected)

    np.testing.assert_allclose(
        logit_sandbox_io.to_canonical_log_probs(raw), lp_expected, atol=1e-5
    )
    np.testing.assert_allclose(
        logit_sandbox_io.to_canonical_log_probs(probs), lp_expected, atol=1e-4
    )
    np.testing.assert_allclose(
        logit_sandbox_io.to_canonical_log_probs(lp_expected), lp_expected, atol=1e-5
    )
    assert logit_sandbox_io.to_canonical_log_probs(np.zeros((0, 8))).shape == (0, 8)
    with pytest.raises(ValueError, match="2D"):
        logit_sandbox_io.to_canonical_log_probs(np.zeros((4,)))
    bad = raw.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        logit_sandbox_io.to_canonical_log_probs(bad)


def test_load_stage2_cache_dir_and_validation() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        rng = np.random.default_rng(3)
        charts = [
            types.SimpleNamespace(
                song_key="pack_a/song_1",
                n_steps=16,
                arrow_codes=rng.integers(0, 10, size=16, dtype=np.int64),
                density=0.3,
            ),
            types.SimpleNamespace(
                song_key="pack_a/song_2",
                n_steps=20,
                arrow_codes=rng.integers(0, 10, size=20, dtype=np.int64),
                density=1.4,
            ),
        ]
        for name in ("k4_itgpt_test_model_a", "k4_ddcl_test_model_b"):
            arrs = {}
            for ci, ch in enumerate(charts):
                z = rng.normal(0.0, 0.3, size=(ch.n_steps, constants.N_ARROW_CLASSES))
                arrs[f"c{ci}"] = special.log_softmax(z, axis=-1).astype(np.float32)
            np.savez(tmp / f"{name}_best_ema_k4_probs_deadbeef.npz", **arrs)

        cache = logit_sandbox_io.load_stage2_cache_dir(tmp, charts)
        assert cache.n_models == 2
        assert cache.n_steps == 36
        assert cache.n_songs == 2
        assert cache.n_charts == 2
        assert cache.n_classes == constants.N_ARROW_CLASSES
        filtered = logit_sandbox_io.load_stage2_cache_dir(
            tmp, charts, allow_models=["itgpt"]
        )
        assert filtered.n_models == 1
        with pytest.raises(logit_sandbox_io.OodFirewallError):
            logit_sandbox_io.load_stage2_cache_dir(tmp / "cute_cache", charts)
        with pytest.raises(FileNotFoundError):
            logit_sandbox_io.load_stage2_cache_dir(
                tmp, charts, allow_models=["nonexistent"]
            )


def test_load_stage2_bundle_and_stage1_member_caches() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        rng = np.random.default_rng(5)
        bundle = tmp / "bundle_id.npz"
        np.savez(
            bundle,
            model_names=np.array(["m0", "m1"]),
            logits=rng.normal(size=(2, 10, 8)).astype(np.float32),
            targets=rng.integers(0, 8, size=10, dtype=np.int64),
            song_ids=np.repeat(["s0", "s1"], 5),
        )
        cache = logit_sandbox_io.load_stage2_bundle_npz(bundle)
        assert cache.n_models == 2
        assert cache.n_steps == 10

        p0 = tmp / "s1_m0.npz"
        y = (np.arange(12) % 2).astype(np.float64)
        sids = np.repeat(["s0", "s1"], 6)
        np.savez(
            p0,
            onset_logits=np.where(y == 1, 2.0, -2.0),
            onset_targets=y,
            hold_probs=np.where(y == 1, 0.8, 0.2),
            hold_targets=y,
            song_ids=sids,
        )
        s1_cache = logit_sandbox_io.load_stage1_member_caches([p0])
        assert s1_cache.hold_probs is not None
        assert s1_cache.onset_probs.shape == (1, 12)
        with pytest.raises(ValueError, match="at least one"):
            logit_sandbox_io.load_stage1_member_caches([])

        # Reject distinct OOD song in hold_song_ids.
        p_ood_h = tmp / "s1_hold_ood.npz"
        np.savez(
            p_ood_h,
            onset_probs=np.full(4, 0.5),
            onset_targets=np.array([0, 1, 0, 1], dtype=np.float64),
            song_ids=np.array(["s0", "s0", "s1", "s1"]),
            hold_probs=np.full(4, 0.5),
            hold_targets=np.array([0, 1, 0, 1], dtype=np.float64),
            hold_song_ids=np.array(["s0", "cute100", "s1", "s1"]),
        )
        with pytest.raises(logit_sandbox_io.OodFirewallError):
            logit_sandbox_io.load_stage1_member_caches([p_ood_h])

        # Reject misaligned onset_targets, song_ids, and hold_targets.
        p_bad_y = tmp / "s1_bad_y.npz"
        np.savez(
            p_bad_y,
            onset_probs=np.full(12, 0.5),
            onset_targets=1.0 - y,
            song_ids=sids,
        )
        with pytest.raises(ValueError, match="onset_targets mismatch"):
            logit_sandbox_io.load_stage1_member_caches([p0, p_bad_y])
        p_bad_s = tmp / "s1_bad_s.npz"
        np.savez(
            p_bad_s,
            onset_probs=np.full(12, 0.5),
            onset_targets=y,
            song_ids=sids[::-1],
        )
        with pytest.raises(ValueError, match="song_ids mismatch"):
            logit_sandbox_io.load_stage1_member_caches([p0, p_bad_s])
        p_bad_h = tmp / "s1_bad_h.npz"
        np.savez(
            p_bad_h,
            onset_probs=np.full(12, 0.5),
            onset_targets=y,
            song_ids=sids,
            hold_probs=np.full(12, 0.5),
            hold_targets=1.0 - y,
            hold_song_ids=sids,
        )
        with pytest.raises(ValueError, match="hold_targets mismatch"):
            logit_sandbox_io.load_stage1_member_caches([p0, p_bad_h])
