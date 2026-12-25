from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pytest

from stepcovnet.stage2 import constants
from tools.research import logit_sandbox_io, logit_sandbox_opt


def _make_cache(
    tmp_path: pathlib.Path, *, overconfident: bool = False
) -> logit_sandbox_io.Stage2Cache:
    rng = np.random.default_rng(7)
    n_models, n_songs, steps_per_song = 4, 6, 40
    n_steps = n_songs * steps_per_song
    n_classes = constants.N_ARROW_CLASSES
    jump_idx = int(np.flatnonzero(np.asarray(constants.IS_JUMP_CLASS))[0])
    hs_idx = int(np.flatnonzero(np.asarray(constants.IS_HOLD_START_CLASS))[0])
    targets = rng.integers(0, 16, size=n_steps, dtype=np.int64)
    targets[::7] = jump_idx
    targets[::11] = hs_idx

    song_ids = np.repeat([f"song_{i}" for i in range(n_songs)], steps_per_song)
    chart_ids = np.repeat(np.arange(n_songs, dtype=np.int64), steps_per_song)
    chart_densities = np.array([0.22, 0.35, 1.2, 1.5, 1.8, 2.1], dtype=np.float64)

    logits = rng.normal(0.0, 0.4, size=(n_models, n_steps, n_classes)).astype(
        np.float32
    )
    scale = 4.5 if overconfident else 2.6
    rows = np.arange(n_steps)
    logits[0, rows, targets] += scale
    logits[1, rows, targets] += np.where(rows % 2 == 0, 1.2, 3.2)
    logits[2, rows, targets] += 0.3
    logits[3] = logits[0] + rng.normal(0.0, 1.2, size=logits[0].shape).astype(
        np.float32
    )

    bundle = tmp_path / "synthetic_opt.npz"
    np.savez(
        bundle,
        model_names=np.array([f"m{i}" for i in range(n_models)]),
        logits=logits,
        targets=targets,
        song_ids=song_ids,
        chart_ids=chart_ids,
        chart_densities=chart_densities,
    )
    return logit_sandbox_io.load_stage2_bundle_npz(bundle)


def test_make_song_cv_folds_has_zero_song_leakage() -> None:
    song_ids = np.array(["a"] * 10 + ["b"] * 9 + ["c"] * 8 + ["d"] * 7 + ["e"] * 6)
    folds = logit_sandbox_opt.make_song_cv_folds(song_ids, n_folds=5)
    assert len(folds) == 5
    seen_val: list[int] = []
    for tr_idx, va_idx in folds:
        assert set(song_ids[tr_idx]).isdisjoint(set(song_ids[va_idx]))
        seen_val.extend(va_idx.tolist())
    assert sorted(seen_val) == list(range(song_ids.size))
    with pytest.raises(ValueError, match="at least 2"):
        logit_sandbox_opt.make_song_cv_folds(np.array(["only"] * 5), n_folds=5)


@pytest.mark.parametrize("method", ["slsqp", "dirichlet", "nelder_mead"])
def test_fit_simplex_weights_nll_prefers_strong_model(method: str) -> None:
    p_true = np.array(
        [[0.85, 0.80, 0.90, 0.75, 0.88, 0.82], [0.10, 0.15, 0.05, 0.20, 0.12, 0.18]],
        dtype=np.float64,
    )
    w = logit_sandbox_opt.fit_simplex_weights_nll(p_true, method=method, seed=1)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert np.all(w >= 0.0)
    assert w[0] > 0.85


def test_fit_simplex_weights_l2_and_validation() -> None:
    p_true = np.array([[0.8, 0.8, 0.7], [0.4, 0.3, 0.5]], dtype=np.float64)
    w_free = logit_sandbox_opt.fit_simplex_weights_nll(p_true, l2_reg=0.0)
    w_reg = logit_sandbox_opt.fit_simplex_weights_nll(p_true, l2_reg=10.0)
    assert abs(w_reg[0] - 0.5) < abs(w_free[0] - 0.5)
    np.testing.assert_allclose(
        logit_sandbox_opt.fit_simplex_weights_nll(p_true[:1]), np.array([1.0])
    )
    with pytest.raises(ValueError, match="Unsupported"):
        logit_sandbox_opt.fit_simplex_weights_nll(p_true, method="invalid")


def test_blend_pruning_and_low_density_calibration() -> None:
    with tempfile.TemporaryDirectory() as td:
        cache = _make_cache(pathlib.Path(td), overconfident=True)
        blend = logit_sandbox_opt.optimize_stage2_blend_cv(cache, n_folds=3)
        assert blend["n_models"] == 4
        assert blend["metrics_at_mean_weights"]["n_steps"] == cache.n_steps
        pruning = logit_sandbox_opt.prune_ensemble_pareto(cache, n_folds=3)
        assert len(pruning["frontier"]) == 4
        assert "top1_at_mean_weights" in pruning["frontier"][0]
        assert pruning["frontier"][0]["speedup_vs_full"] == pytest.approx(4.0)
        assert pruning["frontier"][-1]["speedup_vs_full"] == pytest.approx(1.0)
        empty_cache = logit_sandbox_io.Stage2Cache(
            (),
            (),
            (),
            np.zeros((0, 0)),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=str),
            np.zeros(0, dtype=np.int64),
            np.zeros(0),
            np.zeros(0),
        )
        with pytest.raises(ValueError, match="empty Stage2Cache"):
            logit_sandbox_opt.prune_ensemble_pareto(empty_cache)
        w = np.array([blend["mean_oof_weights"][n] for n in cache.model_names])
        cal = logit_sandbox_opt.sweep_low_density_calibration_cv(cache, w, n_folds=3)
        assert cal["status"] == "ok"
        assert cal["n_steps"] == 80
        empty_cal = logit_sandbox_opt.sweep_low_density_calibration_cv(
            cache, w, max_eff_td=0.01
        )
        assert empty_cal["status"] == "no_low_density_steps"


def test_optimize_stage1_blend_cv_separates_onset_and_hold() -> None:
    n = 60
    song_ids = np.repeat(["s0", "s1", "s2", "s3"], 15)
    y_on = (np.arange(n) % 3 == 0).astype(np.float64)
    y_hd = (np.arange(n) % 4 == 0).astype(np.float64)
    s1_cache = logit_sandbox_io.Stage1Cache(
        model_names=("s1_m0", "s1_m1"),
        onset_probs=np.stack(
            [np.where(y_on == 1, 0.9, 0.1), np.where(y_on == 1, 0.55, 0.45)]
        ),
        onset_targets=y_on,
        song_ids=song_ids,
        hold_probs=np.stack(
            [np.where(y_hd == 1, 0.55, 0.45), np.where(y_hd == 1, 0.92, 0.08)]
        ),
        hold_targets=y_hd,
        hold_song_ids=song_ids,
    )
    res = logit_sandbox_opt.optimize_stage1_blend_cv(s1_cache, n_folds=4)
    assert res["onset"]["mean_oof_weights"]["s1_m0"] > 0.9
    assert res["hold"]["mean_oof_weights"]["s1_m1"] > 0.9
    # Empty ECE & evaluate_stage2_predictions + temperature scaling + Stage1 without hold + forward-only prune.
    assert logit_sandbox_opt._ece(np.array([]), np.array([])) == 0.0
    s2 = logit_sandbox_io.Stage2Cache(
        model_names=("m0",),
        model_paths=("m0.npz",),
        log_probs=(np.log(np.full((4, 256), 1.0 / 256.0, dtype=np.float32)),),
        p_true=np.full((1, 4), 1.0 / 256.0, dtype=np.float64),
        targets=np.array([0, 1, 2, 3], dtype=np.int64),
        song_ids=np.array(["s0", "s0", "s1", "s1"]),
        chart_ids=np.array([0, 0, 0, 0], dtype=np.int64),
        chart_densities=np.array([1.0]),
        step_densities=np.array([1.0, 1.0, 1.0, 1.0]),
    )
    assert (
        logit_sandbox_opt.evaluate_stage2_predictions(
            s2, np.ones(1), indices=np.array([], dtype=np.int64)
        )["n_steps"]
        == 0.0
    )
    assert (
        logit_sandbox_opt.evaluate_stage2_predictions(s2, np.ones(1), temperature=1.5)[
            "n_steps"
        ]
        == 4.0
    )
    s1_no_hold = logit_sandbox_io.Stage1Cache(
        model_names=("s1_m0",),
        onset_probs=s1_cache.onset_probs[:1],
        onset_targets=y_on,
        song_ids=song_ids,
    )
    assert "hold" not in logit_sandbox_opt.optimize_stage1_blend_cv(
        s1_no_hold, n_folds=2
    )
    assert (
        logit_sandbox_opt.prune_ensemble_pareto(s2, n_folds=2, strategy="forward")[
            "recommended_k"
        ]
        == 1
    )
    assert (
        logit_sandbox_opt.prune_ensemble_pareto(s2, n_folds=2, strategy="backward")[
            "recommended_k"
        ]
        == 1
    )


def test_sweep_low_density_calibration_skips_zero_weight_models() -> None:
    lp = np.log(np.full((4, 256), 1.0 / 256.0, dtype=np.float32))
    s2_two = logit_sandbox_io.Stage2Cache(
        model_names=("m0", "m1"),
        model_paths=("m0.npz", "m1.npz"),
        log_probs=(lp, lp),
        p_true=np.full((2, 4), 1.0 / 256.0, dtype=np.float64),
        targets=np.array([0, 1, 2, 3], dtype=np.int64),
        song_ids=np.array(["s0", "s0", "s1", "s1"]),
        chart_ids=np.array([0, 0, 0, 0], dtype=np.int64),
        chart_densities=np.array([1.0]),
        step_densities=np.array([1.0, 1.0, 1.0, 1.0]),
    )
    assert s2_two.n_models == 2
    low_zero = logit_sandbox_opt.sweep_low_density_calibration_cv(
        s2_two,
        np.array([1.0, 0.0], dtype=np.float64),
        max_eff_td=1e6,
        temperatures=(0.5, 1.0),
        n_folds=2,
    )
    assert low_zero["status"] == "ok"
    assert low_zero["n_steps"] == s2_two.n_steps
