from __future__ import annotations

import pathlib
import tempfile
import types

import numpy as np
import pytest
from scipy import special

from stepcovnet.stage2 import constants
from tools import logit_sandbox


def _make_synthetic_bundle(
    tmp_path: pathlib.Path,
    *,
    n_models: int = 4,
    n_songs: int = 6,
    steps_per_song: int = 40,
    n_classes: int = constants.N_ARROW_CLASSES,
    seed: int = 7,
    overconfident: bool = False,
) -> tuple[pathlib.Path, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_steps = n_songs * steps_per_song
    jump_idx = int(np.flatnonzero(np.asarray(constants.IS_JUMP_CLASS))[0])
    hs_idx = int(np.flatnonzero(np.asarray(constants.IS_HOLD_START_CLASS))[0])
    targets = rng.integers(0, min(16, n_classes), size=n_steps, dtype=np.int64)
    targets[::7] = jump_idx
    targets[::11] = hs_idx

    song_ids = np.repeat([f"song_{i}" for i in range(n_songs)], steps_per_song)
    chart_ids = np.repeat(np.arange(n_songs, dtype=np.int64), steps_per_song)
    # First 2 songs are low eff_td (<0.40), remaining are higher.
    chart_densities = np.array(
        [0.22, 0.35] + [1.2 + 0.3 * i for i in range(max(0, n_songs - 2))],
        dtype=np.float64,
    )[:n_songs]

    logits = rng.normal(0.0, 0.4, size=(n_models, n_steps, n_classes)).astype(
        np.float32
    )
    # Make model 0 strong, model 1 complementary, model 2 weak, model 3 noisy clone.
    scale = 4.5 if overconfident else 2.6
    row_idx = np.arange(n_steps)
    logits[0, row_idx, targets] += scale
    if n_models > 1:
        logits[1, row_idx, targets] += np.where(row_idx % 2 == 0, 1.2, 3.2)
    if n_models > 2:
        logits[2, row_idx, targets] += 0.3
    if n_models > 3:
        logits[3] = logits[0] + rng.normal(0.0, 1.2, size=logits[0].shape).astype(
            np.float32
        )

    bundle = tmp_path / "synthetic_id_val.npz"
    np.savez(
        bundle,
        model_names=np.array([f"m{i}" for i in range(n_models)]),
        logits=logits,
        targets=targets,
        song_ids=song_ids,
        chart_ids=chart_ids,
        chart_densities=chart_densities,
    )
    return bundle, targets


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
    ],
)
def test_ood_firewall_blocks_blind_paths(bad_path: str) -> None:
    with pytest.raises(logit_sandbox.OodFirewallError):
        logit_sandbox.assert_not_ood_path(bad_path, allow_outer_promotion_gate=False)
    # Explicit outer gate flag allows inspection.
    logit_sandbox.assert_not_ood_path(bad_path, allow_outer_promotion_gate=True)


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
    logit_sandbox.assert_not_ood_path(good_path)


def test_to_canonical_log_probs_handles_all_formats() -> None:
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(12, 8)).astype(np.float32)
    lp_expected = special.log_softmax(raw, axis=-1).astype(np.float32)
    probs = np.exp(lp_expected)

    np.testing.assert_allclose(
        logit_sandbox.to_canonical_log_probs(raw), lp_expected, atol=1e-5
    )
    np.testing.assert_allclose(
        logit_sandbox.to_canonical_log_probs(probs), lp_expected, atol=1e-4
    )
    np.testing.assert_allclose(
        logit_sandbox.to_canonical_log_probs(lp_expected), lp_expected, atol=1e-5
    )
    assert logit_sandbox.to_canonical_log_probs(np.zeros((0, 8))).shape == (0, 8)
    with pytest.raises(ValueError, match="2D"):
        logit_sandbox.to_canonical_log_probs(np.zeros((4,)))
    bad = raw.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        logit_sandbox.to_canonical_log_probs(bad)


def test_make_song_cv_folds_has_zero_song_leakage() -> None:
    song_ids = np.array(["a"] * 10 + ["b"] * 9 + ["c"] * 8 + ["d"] * 7 + ["e"] * 6)
    folds = logit_sandbox.make_song_cv_folds(song_ids, n_folds=5)
    assert len(folds) == 5
    seen_val: list[int] = []
    for tr_idx, va_idx in folds:
        tr_songs = set(song_ids[tr_idx])
        va_songs = set(song_ids[va_idx])
        assert tr_songs.isdisjoint(va_songs)
        seen_val.extend(va_idx.tolist())
    assert sorted(seen_val) == list(range(song_ids.size))
    with pytest.raises(ValueError, match="at least 2"):
        logit_sandbox.make_song_cv_folds(np.array(["only"] * 5), n_folds=5)


@pytest.mark.parametrize("method", ["slsqp", "dirichlet", "nelder_mead"])
def test_fit_simplex_weights_nll_prefers_strong_model(method: str) -> None:
    p_true = np.array(
        [
            [0.85, 0.80, 0.90, 0.75, 0.88, 0.82],
            [0.10, 0.15, 0.05, 0.20, 0.12, 0.18],
        ],
        dtype=np.float64,
    )
    w = logit_sandbox.fit_simplex_weights_nll(p_true, method=method, seed=1)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert np.all(w >= 0.0)
    assert w[0] > 0.85


def test_fit_simplex_weights_l2_and_validation() -> None:
    p_true = np.array([[0.8, 0.8, 0.7], [0.4, 0.3, 0.5]], dtype=np.float64)
    w_free = logit_sandbox.fit_simplex_weights_nll(p_true, l2_reg=0.0)
    w_reg = logit_sandbox.fit_simplex_weights_nll(p_true, l2_reg=10.0)
    assert abs(w_reg[0] - 0.5) < abs(w_free[0] - 0.5)
    np.testing.assert_allclose(
        logit_sandbox.fit_simplex_weights_nll(p_true[:1]), np.array([1.0])
    )
    with pytest.raises(ValueError, match="Unsupported"):
        logit_sandbox.fit_simplex_weights_nll(p_true, method="invalid")


def test_bundle_blend_pruning_and_calibration() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        bundle, _ = _make_synthetic_bundle(tmp, overconfident=True)
        cache = logit_sandbox.load_stage2_bundle_npz(bundle)
        assert cache.n_models == 4
        assert cache.n_songs == 6

        report = logit_sandbox.build_sandbox_report(cache, n_folds=3, method="slsqp")
        assert report["schema_version"] == 1
        assert report["outer_promotion_gate"] is False
        assert report["dataset"]["n_models"] == 4
        assert len(report["pruning_pareto"]["frontier"]) == 4
        speedups = [r["speedup_vs_full"] for r in report["pruning_pareto"]["frontier"]]
        assert speedups[0] == pytest.approx(4.0)
        assert speedups[-1] == pytest.approx(1.0)
        assert report["low_eff_td_calibration"]["status"] == "ok"
        assert report["low_eff_td_calibration"]["n_steps"] == 80
        md = logit_sandbox.render_markdown_report(report)
        assert "# Logit Sandbox Report" in md
        assert "Pareto" in md


def test_load_stage2_cache_dir_and_champion_parity() -> None:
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
        name_a = "k4_itgpt_test_model_a"
        name_b = "k4_ddcl_test_model_b"
        for name, boost in ((name_a, 2.5), (name_b, 1.0)):
            arrs = {}
            for ci, ch in enumerate(charts):
                z = rng.normal(0.0, 0.3, size=(ch.n_steps, constants.N_ARROW_CLASSES))
                z[np.arange(ch.n_steps), ch.arrow_codes] += boost
                arrs[f"c{ci}"] = special.log_softmax(z, axis=-1).astype(np.float32)
            np.savez(tmp / f"{name}_best_ema_k4_probs_deadbeef.npz", **arrs)

        cache = logit_sandbox.load_stage2_cache_dir(tmp, charts)
        assert cache.n_models == 2
        assert cache.n_steps == 36

        champ_json = tmp / "champion.json"
        champ_json.write_text(
            '{"stage2": {"models": ['
            f'{{"path": "models/{name_a}/best.pt", "weight": 0.7}}, '
            f'{{"path": "models/{name_b}/best.pt", "weight": 0.3}}'
            "]}}",
            encoding="utf-8",
        )
        champ_w, matched = logit_sandbox.load_champion_stage2_weights(
            champ_json, cache.model_names
        )
        assert len(matched) == 2
        # Sorted cache order is [model_b, model_a] -> [0.3, 0.7].
        np.testing.assert_allclose(champ_w, np.array([0.3, 0.7]), atol=1e-6)
        m_direct = logit_sandbox.evaluate_stage2_predictions(cache, champ_w)
        report = logit_sandbox.build_sandbox_report(
            cache, n_folds=2, champion_path=champ_json
        )
        assert report["champion_parity"]["champion_metrics"]["nll"] == pytest.approx(
            m_direct["nll"], abs=1e-9
        )

        # Reject missing/OOD cache path
        with pytest.raises(logit_sandbox.OodFirewallError):
            logit_sandbox.load_stage2_cache_dir(tmp / "cute_cache", charts)


def test_stage1_member_blend_and_dir_inspect() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        n = 60
        song_ids = np.repeat(["s0", "s1", "s2", "s3"], 15)
        y_on = (np.arange(n) % 3 == 0).astype(np.float64)
        y_hd = (np.arange(n) % 4 == 0).astype(np.float64)

        # Model 0 excels at onset, Model 1 excels at hold.
        p_on_0 = np.where(y_on == 1, 0.9, 0.1)
        p_on_1 = np.where(y_on == 1, 0.55, 0.45)
        p_hd_0 = np.where(y_hd == 1, 0.55, 0.45)
        p_hd_1 = np.where(y_hd == 1, 0.92, 0.08)

        p0 = tmp / "s1_m0.npz"
        p1 = tmp / "s1_m1.npz"
        np.savez(
            p0,
            onset_probs=p_on_0,
            onset_targets=y_on,
            hold_probs=p_hd_0,
            hold_targets=y_hd,
            song_ids=song_ids,
        )
        np.savez(
            p1,
            onset_probs=p_on_1,
            onset_targets=y_on,
            hold_probs=p_hd_1,
            hold_targets=y_hd,
            song_ids=song_ids,
        )
        s1_cache = logit_sandbox.load_stage1_member_caches([p0, p1])
        res = logit_sandbox.optimize_stage1_blend_cv(s1_cache, n_folds=4)
        assert res["onset"]["mean_oof_weights"]["s1_m0"] > 0.9
        assert res["hold"]["mean_oof_weights"]["s1_m1"] > 0.9

        s1_dir = tmp / "_s1_cache"
        (s1_dir / "onsets").mkdir(parents=True)
        (s1_dir / "onsets" / "a.npy").write_bytes(b"")
        summary = logit_sandbox.inspect_stage1_dir(s1_dir)
        assert summary["exists"] is True
        assert summary["subdirs"]["onsets"] == 1
        assert summary["has_per_model_logits"] is False
