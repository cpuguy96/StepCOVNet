from __future__ import annotations

import pathlib
import tempfile
import types

import numpy as np
import pytest
from scipy import special

from stepcovnet.stage2 import constants
from tools.research import logit_sandbox_io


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


def test_logit_sandbox_io_remaining_edge_branches() -> None:
    import json
    from unittest import mock

    import torch

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        # Custom ood_tokens branch.
        logit_sandbox_io.assert_not_ood_path(
            "secret_holdout", ood_tokens=("other",), allow_outer_promotion_gate=False
        )
        # _safe_path relative + _derive_model_name fallback.
        assert (
            logit_sandbox_io._safe_path("sub/a.json", root, False, "ctx")
            == root / "sub/a.json"
        )
        assert (
            logit_sandbox_io._derive_model_name(root / "plain_model.npz")
            == "plain_model"
        )

        # load_stage2_manifest_charts: bad extension, .json, and .pt.
        bad_ext = root / "m.txt"
        bad_ext.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported manifest"):
            logit_sandbox_io.load_stage2_manifest_charts(bad_ext, repo_root=root)

        ds_cfg = {
            "training_index_path": "idx.json",
            "data_root": "data",
            "extra_sources": [["ei.json", "er"]],
        }
        j_src = root / "cfg.json"
        j_src.write_text(json.dumps({"dataset": ds_cfg}), encoding="utf-8")
        pt_src = root / "ckpt.pt"
        torch.save({"experiment": {"dataset": ds_cfg}}, pt_src)
        fake_chart = types.SimpleNamespace(song_key="pack/s0")
        with mock.patch.object(
            logit_sandbox_io.datasets,
            "load_selection_split",
            return_value=[fake_chart],
            autospec=True,
        ):
            assert logit_sandbox_io.load_stage2_manifest_charts(
                j_src, repo_root=root
            ) == [fake_chart]
            assert logit_sandbox_io.load_stage2_manifest_charts(
                pt_src, repo_root=root
            ) == [fake_chart]

        # load_stage2_cache_dir: mismatched chart count & mismatched array shape.
        ch = types.SimpleNamespace(
            song_key="pack/s0", n_steps=4, arrow_codes=np.zeros(4, dtype=np.int64)
        )
        c_bad_cnt = root / "m_k4_probs_1.npz"
        np.savez(
            c_bad_cnt,
            c0=np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32),
            c1=np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32),
        )
        with pytest.raises(ValueError, match="expected 1 charts"):
            logit_sandbox_io.load_stage2_cache_dir(root, [ch])
        c_bad_cnt.unlink()
        c_bad_sh = root / "m_k4_probs_2.npz"
        np.savez(
            c_bad_sh, c0=np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32)
        )
        with pytest.raises(ValueError, match="shape"):
            logit_sandbox_io.load_stage2_cache_dir(root, [ch])

        # load_stage1_member_caches: hold_song_ids mismatch + missing hold_probs branch.
        p1 = root / "s1_a.npz"
        p2 = root / "s1_b.npz"
        p3 = root / "s1_c.npz"
        y = np.array([0, 1], dtype=np.float64)
        np.savez(
            p1,
            onset_probs=np.array([0.2, 0.8]),
            onset_targets=y,
            song_ids=np.array(["s0", "s1"]),
            hold_probs=np.array([0.3, 0.7]),
            hold_targets=y,
            hold_song_ids=np.array(["s0", "s1"]),
        )
        np.savez(
            p2,
            onset_probs=np.array([0.2, 0.8]),
            onset_targets=y,
            song_ids=np.array(["s0", "s1"]),
            hold_probs=np.array([0.3, 0.7]),
            hold_targets=y,
            hold_song_ids=np.array(["s1", "s0"]),
        )
        with pytest.raises(ValueError, match="hold_song_ids mismatch"):
            logit_sandbox_io.load_stage1_member_caches([p1, p2])
        np.savez(
            p3,
            onset_probs=np.array([0.2, 0.8]),
            onset_targets=y,
            song_ids=np.array(["s0", "s1"]),
        )
        assert logit_sandbox_io.load_stage1_member_caches([p3]).hold_probs is None
        # Hold entry without hold_targets skipped cleanly.
        p4 = root / "s1_d.npz"
        np.savez(
            p4,
            onset_probs=np.array([0.2, 0.8]),
            onset_targets=y,
            song_ids=np.array(["s0", "s1"]),
            hold_probs=np.array([0.3, 0.7]),
        )
        assert logit_sandbox_io.load_stage1_member_caches([p4]).hold_targets is None
        # Two matching hold_targets/hold_song_ids files hit 540->507 cleanly.
        p5 = root / "s1_e.npz"
        np.savez(
            p5,
            onset_probs=np.array([0.2, 0.8]),
            onset_targets=y,
            song_ids=np.array(["s0", "s1"]),
            hold_probs=np.array([0.3, 0.7]),
            hold_targets=y,
            hold_song_ids=np.array(["s0", "s1"]),
        )
        assert (
            logit_sandbox_io.load_stage1_member_caches([p1, p5]).hold_probs is not None
        )
