from __future__ import annotations

import json
import pathlib
import tempfile
import time
import warnings
import wave
from typing import TypedDict
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.core import ood_firewall
from stepcovnet.generator import arrow_models, best_of_n_rerank, selection_audio
from stepcovnet.musicality import bt_verifier, bt_verifier_cli, metrics, s2a, verifier
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import constants, models


def _code(row: str) -> int:
    mapping = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 2}
    return sum(mapping[ch] * (4 ** (3 - idx)) for idx, ch in enumerate(row))


class _PairDict(TypedDict):
    pack: str
    win: dict[str, float | None]
    lose: dict[str, float | None]


def _make_synthetic_pairs(
    n_packs: int = 5, pairs_per_pack: int = 6, seed: int = 7
) -> list[_PairDict]:
    rng = np.random.default_rng(seed)
    names = bt_verifier.DEFAULT_FEATURE_NAMES
    pairs: list[_PairDict] = []
    for p_idx in range(n_packs):
        pack = f"id_pack_{p_idx}"
        for _ in range(pairs_per_pack):
            win: dict[str, float | None] = {}
            lose: dict[str, float | None] = {}
            for name in names:
                base = float(rng.normal(0.0, 0.2))
                win[name] = base
                lose[name] = base
            win["hold_sustain_db"] = 0.8 + float(rng.normal(0.0, 0.1))
            lose["hold_sustain_db"] = -0.6 + float(rng.normal(0.0, 0.1))
            win["generic_staircase_rate"] = 0.02 + abs(float(rng.normal(0.0, 0.02)))
            lose["generic_staircase_rate"] = 0.45 + abs(float(rng.normal(0.0, 0.05)))
            win["pitch_repeat_jack_lift"] = 0.03 + float(rng.normal(0.0, 0.005))
            lose["pitch_repeat_jack_lift"] = -0.02 + float(rng.normal(0.0, 0.005))
            win["viterbi_flow_cost"] = 0.12 + abs(float(rng.normal(0.0, 0.03)))
            lose["viterbi_flow_cost"] = 0.65 + abs(float(rng.normal(0.0, 0.08)))
            win["s2a_soft_jump_f1"] = 0.85
            lose["s2a_soft_jump_f1"] = 0.35
            pairs.append({"pack": pack, "win": win, "lose": lose})
    # Include an optional None and non-finite entry to exercise imputation.
    pairs[0]["win"]["motif_k4_lift"] = None
    pairs[0]["lose"]["motif_k4_lift"] = float("nan")
    return pairs


def _build_constant_ensemble(
    member_biases: list[float],
    feature_names: tuple[str, ...] = ("hold_sustain_db", "generic_staircase_rate"),
) -> bt_verifier.BTVerifierEnsemble:
    ens = bt_verifier.BTVerifierEnsemble(
        feature_names,
        n_members=len(member_biases),
        hidden_dim=4,
        dropout=0.0,
    )
    with torch.no_grad():
        for member, bias in zip(ens.members, member_biases, strict=True):
            for param in member.parameters():
                param.zero_()
            net = member.net
            assert isinstance(net, torch.nn.Sequential)
            last = net[-1]
            assert isinstance(last, torch.nn.Linear)
            last.bias.fill_(bias)
    ens.eval()
    return ens


def _build_linear_feature_ensemble(
    feature_name: str,
    weight: float,
    *,
    feature_names: tuple[str, ...] = bt_verifier.DEFAULT_FEATURE_NAMES,
    n_members: int = 5,
) -> bt_verifier.BTVerifierEnsemble:
    ens = bt_verifier.BTVerifierEnsemble(
        feature_names,
        n_members=n_members,
        hidden_dim=4,
        dropout=0.0,
    )
    feat_idx = feature_names.index(feature_name)
    with torch.no_grad():
        for member in ens.members:
            for param in member.parameters():
                param.zero_()
            inp = member.input_layer
            net = member.net
            assert isinstance(inp, torch.nn.Linear)
            assert isinstance(net, torch.nn.Sequential)
            inp.weight[0, feat_idx] = 1.0
            inp.bias[0] = 0.0
            mid = net[2]
            last = net[4]
            assert isinstance(mid, torch.nn.Linear)
            assert isinstance(last, torch.nn.Linear)
            mid.weight[0, 0] = 1.0
            last.weight[0, 0] = weight
    ens.eval()
    return ens


def _build_tiny_itgpt() -> tuple[
    torch.nn.Module, selection_config.SelectionExperimentConfig
]:
    torch.manual_seed(0)
    exp = selection_config.SelectionExperimentConfig(
        dataset=selection_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="none",
            context_len=32,
        ),
        model=selection_config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_layers=1,
            dropout_rate=0.0,
        ),
        run=selection_config.SelectionRunConfig(),
    )
    return models.build_selection_model(exp).eval(), exp


def test_bt_ensemble_validation_and_normalization_errors() -> None:
    with pytest.raises(ValueError, match="bare str"):
        bt_verifier.BTVerifierEnsemble("hold_sustain_db")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty string"):
        bt_verifier.BTVerifierEnsemble(["ok", "  "])
    with pytest.raises(ValueError, match="non-empty"):
        bt_verifier.BTVerifierEnsemble([])
    with pytest.raises(ValueError, match="unique"):
        bt_verifier.BTVerifierEnsemble(["a", "a"])
    for bad_n in (0, True, 1.5):
        with pytest.raises(ValueError, match="n_members"):
            bt_verifier.BTVerifierEnsemble(["a"], n_members=bad_n)  # type: ignore[arg-type]
    for bad_h in (0, False, 2.5):
        with pytest.raises(ValueError, match="hidden_dim"):
            bt_verifier.BTVerifierEnsemble(["a"], hidden_dim=bad_h)  # type: ignore[arg-type]
    for bad_d in (-0.1, 1.0, float("nan"), True, "0.1"):
        with pytest.raises(ValueError, match="dropout"):
            bt_verifier.BTVerifierEnsemble(["a"], dropout=bad_d)  # type: ignore[arg-type]

    ens = bt_verifier.BTVerifierEnsemble(["a", "b"], n_members=3, hidden_dim=8)
    with pytest.raises(ValueError, match="length 2"):
        ens.set_normalization(np.zeros(3), np.ones(2))
    with pytest.raises(ValueError, match="finite"):
        ens.set_normalization(np.array([np.nan, 0.0]), np.ones(2))
    with pytest.raises(ValueError, match="strictly > 0"):
        ens.set_normalization(np.zeros(2), np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="shape \\(B, 2\\)"):
        ens.standardize(torch.zeros(4))
    with pytest.raises(ValueError, match="shape \\(B, 2\\)"):
        ens.score_feature_matrix(np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="uncertainty_mode"):
        ens.score_feature_matrix(
            np.zeros((1, 2), dtype=np.float32), uncertainty_mode="bad"
        )
    for bad_lam in (-0.1, float("inf"), True):
        with pytest.raises(ValueError, match="uwo_lambda"):
            ens.score_feature_matrix(
                np.zeros((1, 2), dtype=np.float32), uwo_lambda=bad_lam
            )


def test_bt_ensemble_uwo_wco_mean_imputation_training_mode_and_latency() -> None:
    member_vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    ens = _build_constant_ensemble(member_vals)
    x = np.array([[np.nan, np.inf]], dtype=np.float32)

    s_mean = ens.score_feature_matrix(x, uncertainty_mode="mean")
    s_uwo = ens.score_feature_matrix(x, uncertainty_mode="uwo", uwo_lambda=0.5)
    s_wco = ens.score_feature_matrix(x, uncertainty_mode="wco")

    expected_mean = float(np.mean(member_vals))
    expected_std = float(np.std(member_vals))
    assert s_mean[0] == pytest.approx(expected_mean)
    assert s_uwo[0] == pytest.approx(expected_mean - 0.5 * expected_std)
    assert s_wco[0] == pytest.approx(min(member_vals))
    assert s_wco[0] < s_uwo[0] < s_mean[0]

    # Empty batch returns shape (0,) with zero PyTorch std() DoF warnings.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        empty_out = ens.score_feature_matrix(
            np.zeros((0, 2), dtype=np.float32), uncertainty_mode="uwo"
        )
    assert empty_out.shape == (0,)
    assert not caught

    # Ensure training mode is restored after inference.
    ens.train()
    assert ens.training
    _ = ens.score_feature_dicts(
        [{"hold_sustain_db": 0.2, "generic_staircase_rate": 0.1}]
    )
    assert ens.training

    # Verify imputation & clipping keep standardized outputs bounded and finite.
    z = ens.standardize(torch.tensor([[1e6, -1e6], [float("nan"), float("inf")]]))
    assert torch.all(torch.isfinite(z))
    assert float(z.max()) <= 6.0
    assert float(z.min()) >= -6.0
    assert float(z[1, 0]) == 0.0 and float(z[1, 1]) == 0.0

    # Latency guard: K=5 MLP ensemble over 20 features must score < 1 ms/chart on CPU.
    full_ens = bt_verifier.BTVerifierEnsemble(n_members=5, hidden_dim=32, dropout=0.0)
    full_ens.eval()
    batch = np.zeros((16, len(bt_verifier.DEFAULT_FEATURE_NAMES)), dtype=np.float32)
    _ = full_ens.score_feature_matrix(batch)
    t0 = time.perf_counter()
    for _ in range(50):
        _ = full_ens.score_feature_matrix(batch)
    ms_per_chart = 1000.0 * (time.perf_counter() - t0) / (50.0 * 16.0)
    assert ms_per_chart < 1.0, (
        f"Expected <1 ms/chart CPU inference, got {ms_per_chart:.3f}"
    )


def test_extract_feature_dict_loss_metrics_and_baseline() -> None:
    sc = verifier.CandidateMusicalityScore(
        score=0.0,
        guardrails_pass=True,
        n_guardrail_failures=0,
        guardrail_failures=(),
        metrics=metrics.ChartMusicalityMetrics(
            hold_sustain_db=0.5,
            pitch_repeat_jack_lift=0.02,
            generic_staircase_rate=0.1,
            viterbi_flow_cost=0.2,
            motif_k4_lift=float("nan"),
        ),
        n_violations=0,
        fast_single_jack_pct=1.0,
        max_same_panel_streak=2,
        two_panel_trill_rate=0.05,
        mean_step_logp=-0.4,
        s2a_stats=s2a.Stage2ACandidateStats(
            kind_logp=-0.3,
            kind_cal_l1=0.05,
            hold_active_logp=-0.2,
            soft_jump_f1=0.8,
            soft_hold_f1=None,
        ),
    )
    row = bt_verifier.extract_candidate_feature_dict(sc)
    assert tuple(row.keys()) == bt_verifier.DEFAULT_FEATURE_NAMES
    assert row["hold_sustain_db"] == pytest.approx(0.5)
    assert row["motif_k4_lift"] is None
    assert row["s2a_soft_jump_f1"] == pytest.approx(0.8)
    assert row["s2a_soft_hold_f1"] is None
    assert row["s2a_kind_logp"] == pytest.approx(-0.3)

    sc_no_s2a = verifier.CandidateMusicalityScore(
        score=0.0,
        guardrails_pass=True,
        n_guardrail_failures=0,
        guardrail_failures=(),
        metrics=metrics.ChartMusicalityMetrics(),
        n_violations=0,
        fast_single_jack_pct=0.0,
        max_same_panel_streak=0,
        two_panel_trill_rate=0.0,
        s2a_stats=None,
    )
    row2 = bt_verifier.extract_candidate_feature_dict(sc_no_s2a)
    assert row2["s2a_kind_logp"] is None

    # Bradley-Terry loss checks.
    assert float(
        bt_verifier.bradley_terry_loss(torch.zeros(4), torch.zeros(4))
    ) == pytest.approx(float(np.log(2.0)))
    assert float(
        bt_verifier.bradley_terry_loss(torch.tensor([3.0]), torch.tensor([-3.0]))
    ) < float(bt_verifier.bradley_terry_loss(torch.tensor([-3.0]), torch.tensor([3.0])))

    # Pairwise metrics: empty, ties, perfect, mismatch.
    with pytest.raises(ValueError, match="mismatch"):
        bt_verifier.compute_pairwise_metrics(np.zeros(2), np.zeros(3))
    assert bt_verifier.compute_pairwise_metrics(np.zeros(0), np.zeros(0)) == {
        "pairwise_acc": 0.5,
        "auroc": 0.5,
    }
    tied = bt_verifier.compute_pairwise_metrics(
        np.array([1.0, 2.0, 1.0]), np.array([1.0, 0.0, 3.0])
    )
    assert tied["pairwise_acc"] == pytest.approx(0.5)
    assert 0.0 <= tied["auroc"] <= 1.0
    perfect = bt_verifier.compute_pairwise_metrics(
        np.array([2.0, 3.0]), np.array([0.0, 1.0])
    )
    assert perfect == {"pairwise_acc": 1.0, "auroc": 1.0}

    # Linear baseline handles None & NaN cleanly.
    lin = bt_verifier.compute_linear_baseline_scores(
        [
            row,
            {"hold_sustain_db": None, "generic_staircase_rate": float("nan")},
        ]
    )
    expected_lin0 = (
        0.8 * 0.5
        + 0.5 * 0.02
        - 1.0 * 0.1
        + 0.3 * (-0.4)
        + 0.3 * (-0.3)
        + 0.5 * (-0.2)
        + 0.8 * 0.8
    )
    assert lin[0] == pytest.approx(expected_lin0)
    assert lin[1] == pytest.approx(0.0)


def test_save_load_roundtrip_and_corruption_guards() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = pathlib.Path(tmp) / "bt_model.pt"
        ens = bt_verifier.BTVerifierEnsemble(["f0", "f1"], n_members=2, hidden_dim=8)
        ens.set_normalization(np.array([1.0, -2.0]), np.array([0.5, 3.0]))
        saved = bt_verifier.save_bt_verifier(ens, ckpt, metadata={"tag": "ok"})
        assert saved == ckpt.resolve()

        loaded, meta = bt_verifier.load_bt_verifier(ckpt)
        assert meta == {"tag": "ok"}
        x = np.array([[0.3, -1.5], [2.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(
            ens.score_feature_matrix(x), loaded.score_feature_matrix(x), atol=1e-6
        )

        # Atomic save cleans up temp file when torch.save fails.
        base_payload = torch.load(ckpt, weights_only=True)
        bad_dir = pathlib.Path(tmp) / "bad"
        bad_dir.mkdir()
        with pytest.raises(ValueError, match="format"):
            bad = dict(base_payload)
            bad["format"] = "wrong"
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="schema_version"):
            bad = dict(base_payload)
            bad["schema_version"] = 999
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="torch.Tensor"):
            bad = dict(base_payload)
            bad["feature_mean"] = [0.0, 0.0]
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="1D"):
            bad = dict(base_payload)
            bad["feature_mean"] = torch.zeros((1, 2))
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="dim mismatch"):
            bad = dict(base_payload)
            bad["feature_mean"] = torch.zeros(3)
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="NaN or Inf"):
            bad = dict(base_payload)
            bad["feature_mean"] = torch.tensor([float("nan"), 0.0])
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="strictly > 0"):
            bad = dict(base_payload)
            bad["feature_std"] = torch.tensor([1.0, 0.0])
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="mapping"):
            bad = dict(base_payload)
            bad["state_dict"] = "nope"
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="keys"):
            bad = dict(base_payload)
            bad["state_dict"] = {}
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="must be a torch.Tensor"):
            bad = dict(base_payload)
            sd = dict(base_payload["state_dict"])
            k0 = next(iter(sd))
            sd[k0] = "not_a_tensor"
            bad["state_dict"] = sd
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="shape"):
            bad = dict(base_payload)
            sd = dict(base_payload["state_dict"])
            k0 = next(iter(sd))
            sd[k0] = torch.zeros((1,))
            bad["state_dict"] = sd
            bt_verifier.validate_bt_verifier_payload(bad)
        with pytest.raises(ValueError, match="NaN or Inf"):
            bad = dict(base_payload)
            sd = dict(base_payload["state_dict"])
            k0 = next(iter(sd))
            sd[k0] = torch.full_like(sd[k0], float("inf"))
            bad["state_dict"] = sd
            bt_verifier.validate_bt_verifier_payload(bad)

        # Non-mapping top-level payload & missing metadata fall back cleanly.
        non_map_pt = bad_dir / "list.pt"
        torch.save([1, 2, 3], non_map_pt)
        with pytest.raises(ValueError, match="must be a mapping"):
            bt_verifier.load_bt_verifier(non_map_pt)

        no_meta_pt = bad_dir / "nometa.pt"
        no_meta_payload = dict(base_payload)
        no_meta_payload["metadata"] = "not-a-dict"
        torch.save(no_meta_payload, no_meta_pt)
        _, empty_meta = bt_verifier.load_bt_verifier(no_meta_pt)
        assert empty_meta == {}


def test_fold_member_normalization_exactness() -> None:
    member = bt_verifier.train_bt_member(
        torch.randn(16, 4),
        torch.randn(16, 4),
        hidden_dim=8,
        dropout=0.0,
        epochs=5,
        seed=3,
    )
    src_mean = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
    src_std = np.array([0.5, 2.0, 1.5, 0.8], dtype=np.float32)
    dst_mean = np.array([0.2, -1.0, 0.1, 2.5], dtype=np.float32)
    dst_std = np.array([0.9, 1.2, 2.0, 1.1], dtype=np.float32)
    x = np.array([[1.2, -1.7, 0.7, 3.1], [0.8, -2.5, -0.1, 2.6]], dtype=np.float32)
    x_src = torch.from_numpy((x - src_mean) / src_std)
    x_dst = torch.from_numpy((x - dst_mean) / dst_std)
    with torch.no_grad():
        before = member(x_src).clone()
    bt_verifier.fold_member_normalization(member, src_mean, src_std, dst_mean, dst_std)
    with torch.no_grad():
        after = member(x_dst)
    torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)


def test_save_bt_verifier_cleans_up_temp_file_on_write_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = pathlib.Path(tmp)
        ckpt = out_dir / "fail.pt"
        ens = bt_verifier.BTVerifierEnsemble(["a"], n_members=1, hidden_dim=4)

        def _boom(obj: object, f: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(torch, "save", _boom)
        with pytest.raises(OSError, match="disk full"):
            bt_verifier.save_bt_verifier(ens, ckpt)
        assert list(out_dir.iterdir()) == []


def test_bt_verifier_cli_json_npz_and_ood_firewall() -> None:
    pairs = _make_synthetic_pairs(n_packs=5, pairs_per_pack=6, seed=11)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        data_json = tmp_p / "general_id_pairs.json"
        data_json.write_text(json.dumps({"pairs": pairs}), encoding="utf-8")
        out_ckpt = tmp_p / "bt_id.pt"

        rc = bt_verifier_cli.main(
            [
                "--data",
                str(data_json),
                "--out",
                str(out_ckpt),
                "--folds",
                "5",
                "--hidden-dim",
                "16",
                "--dropout",
                "0.0",
                "--epochs",
                "60",
                "--seed",
                "42",
            ]
        )
        assert rc == 0
        assert out_ckpt.is_file()
        report_path = tmp_p / "bt_id_cv_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["n_pairs"] == 30
        assert report["n_packs"] == 5
        assert report["n_folds"] == 5
        assert report["oof_bt_pairwise_acc"] >= 0.90
        assert report["oof_bt_auroc"] >= 0.90
        assert "linear_baseline_pairwise_acc" in report
        assert "linear_baseline_auroc" in report
        # Every pack appears in exactly one validation fold (strict pack-grouped CV).
        seen_packs: list[str] = []
        for fold in report["folds"]:
            seen_packs.extend(fold["val_packs"])
        assert sorted(seen_packs) == sorted({f"id_pack_{i}" for i in range(5)})

        loaded, meta = bt_verifier.load_bt_verifier(out_ckpt)
        assert loaded.n_members == 5
        assert meta["n_pairs"] == 30

        # NPZ round-trip including default feature_names fallback and metadata_json.
        feat_names = bt_verifier.DEFAULT_FEATURE_NAMES
        x_win = bt_verifier.rows_to_feature_matrix(
            [p["win"] for p in pairs], feat_names
        )
        x_lose = bt_verifier.rows_to_feature_matrix(
            [p["lose"] for p in pairs], feat_names
        )
        packs_arr = np.asarray([p["pack"] for p in pairs])
        # Also test all-NaN column handling in _fit_norm_stats.
        x_win[:, 9] = np.nan
        x_lose[:, 9] = np.nan
        npz_path = tmp_p / "general_id_pairs.npz"
        np.savez(
            npz_path,
            win=x_win,
            lose=x_lose,
            packs=packs_arr,
            metadata_json=np.array(json.dumps({"suite": "general_id"})),
        )
        out_npz_ckpt = tmp_p / "bt_npz.pt"
        assert (
            bt_verifier_cli.main(
                [
                    "--data",
                    str(npz_path),
                    "--out",
                    str(out_npz_ckpt),
                    "--folds",
                    "5",
                    "--hidden-dim",
                    "8",
                    "--epochs",
                    "10",
                ]
            )
            == 0
        )

        # NPZ with explicit feature_names.
        npz_named = tmp_p / "named.npz"
        np.savez(
            npz_named,
            win=x_win[:, :3],
            lose=x_lose[:, :3],
            packs=packs_arr,
            feature_names=np.asarray(["f0", "f1", "f2"]),
        )
        xw_n, xl_n, p_n, fn_n, _, _ = bt_verifier_cli.load_paired_dataset(npz_named)
        assert xw_n.shape == xl_n.shape == (30, 3)
        assert len(p_n) == 30
        assert fn_n == ("f0", "f1", "f2")

        # Blind OOD firewall blocks paths, JSON fields/packs, and NPZ packs/metadata.
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_cli.main(
                ["--data", str(tmp_p / "blind_ood_pairs.json"), "--out", str(out_ckpt)]
            )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_cli.main(
                ["--data", str(data_json), "--out", str(tmp_p / "cute_bt.pt")]
            )
        ood_pack_json = tmp_p / "hidden_pack.json"
        bad_pairs: list[_PairDict] = [
            {
                "pack": "SweetArrows" if i == 0 else p["pack"],
                "win": p["win"],
                "lose": p["lose"],
            }
            for i, p in enumerate(pairs)
        ]
        ood_pack_json.write_text(json.dumps({"pairs": bad_pairs}), encoding="utf-8")
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_cli.load_paired_dataset(ood_pack_json)

        ood_meta_json = tmp_p / "hidden_meta.json"
        ood_meta_json.write_text(
            json.dumps({"manifest": "data/ood_multigenre/index.json", "pairs": pairs}),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_cli.load_paired_dataset(ood_meta_json)

        ood_npz = tmp_p / "hidden_meta.npz"
        np.savez(
            ood_npz,
            win=x_win,
            lose=x_lose,
            packs=packs_arr,
            metadata_json=np.array(json.dumps({"suite": "mg_ood"})),
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_cli.load_paired_dataset(ood_npz)


def test_bt_verifier_cli_schema_errors() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        bad_ext = tmp_p / "pairs.txt"
        bad_ext.write_text("hi", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported dataset extension"):
            bt_verifier_cli.load_paired_dataset(bad_ext)

        list_json = tmp_p / "list.json"
        list_json.write_text("[]", encoding="utf-8")
        with pytest.raises(ValueError, match="top-level object"):
            bt_verifier_cli.load_paired_dataset(list_json)

        empty_json = tmp_p / "empty.json"
        empty_json.write_text(json.dumps({"pairs": []}), encoding="utf-8")
        with pytest.raises(ValueError, match="non-empty 'pairs'"):
            bt_verifier_cli.load_paired_dataset(empty_json)

        bad_item_json = tmp_p / "bad_item.json"
        bad_item_json.write_text(json.dumps({"pairs": ["x"]}), encoding="utf-8")
        with pytest.raises(ValueError, match="must be an object"):
            bt_verifier_cli.load_paired_dataset(bad_item_json)

        no_wl_json = tmp_p / "no_wl.json"
        no_wl_json.write_text(
            json.dumps({"pairs": [{"pack": "p0", "win": {}}]}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="'win' and 'lose'"):
            bt_verifier_cli.load_paired_dataset(no_wl_json)

        empty_pack_json = tmp_p / "empty_pack.json"
        empty_pack_json.write_text(
            json.dumps({"pairs": [{"pack": "  ", "win": {}, "lose": {}}]}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Empty pack name"):
            bt_verifier_cli.load_paired_dataset(empty_pack_json)

        # NPZ errors.
        miss_npz = tmp_p / "miss.npz"
        np.savez(miss_npz, win=np.zeros((1, 2)))
        with pytest.raises(ValueError, match="missing required"):
            bt_verifier_cli.load_paired_dataset(miss_npz)

        shape_npz = tmp_p / "shape.npz"
        np.savez(
            shape_npz,
            win=np.zeros((2, 2)),
            lose=np.zeros((2, 3)),
            packs=np.asarray(["p0", "p1"]),
        )
        with pytest.raises(ValueError, match="shape mismatch"):
            bt_verifier_cli.load_paired_dataset(shape_npz)

        dim_npz = tmp_p / "dim.npz"
        np.savez(
            dim_npz,
            win=np.zeros((2, 2)),
            lose=np.zeros((2, 2)),
            packs=np.asarray(["p0", "p1"]),
            feature_names=np.asarray(["a", "b", "c"]),
        )
        with pytest.raises(ValueError, match="feature dim"):
            bt_verifier_cli.load_paired_dataset(dim_npz)

        packlen_npz = tmp_p / "packlen.npz"
        np.savez(
            packlen_npz,
            win=np.zeros((2, 2)),
            lose=np.zeros((2, 2)),
            packs=np.asarray(["p0"]),
            feature_names=np.asarray(["a", "b"]),
        )
        with pytest.raises(ValueError, match="packs length"):
            bt_verifier_cli.load_paired_dataset(packlen_npz)

        zero_npz = tmp_p / "zero.npz"
        np.savez(
            zero_npz,
            win=np.zeros((0, 2)),
            lose=np.zeros((0, 2)),
            packs=np.asarray([], dtype=str),
            feature_names=np.asarray(["a", "b"]),
        )
        with pytest.raises(ValueError, match="at least one pair"):
            bt_verifier_cli.load_paired_dataset(zero_npz)

        # Too few packs for requested folds.
        two_packs = tmp_p / "two_packs.npz"
        np.savez(
            two_packs,
            win=np.zeros((2, 2)),
            lose=np.zeros((2, 2)),
            packs=np.asarray(["p0", "p1"]),
            feature_names=np.asarray(["a", "b"]),
        )
        with pytest.raises(ValueError, match="Need at least n_folds=5"):
            bt_verifier_cli.main(
                ["--data", str(two_packs), "--out", str(tmp_p / "o.pt"), "--folds", "5"]
            )

        # Non-mapping NPZ metadata_json (clean strings allowed, OOD blocked).
        nonmap_npz = tmp_p / "nonmap.npz"
        np.savez(
            nonmap_npz,
            win=np.ones((2, 2)),
            lose=np.zeros((2, 2)),
            packs=np.asarray(["p0", "p1"]),
            feature_names=np.asarray(["a", "b"]),
            metadata_json=np.array(json.dumps(["general", "id"])),
        )
        xw, _, _, _, _, _ = bt_verifier_cli.load_paired_dataset(nonmap_npz)
        assert xw.shape == (2, 2)

        nonmap_hidden_npz = tmp_p / "nonmap_hidden.npz"
        np.savez(
            nonmap_hidden_npz,
            win=np.ones((2, 2)),
            lose=np.zeros((2, 2)),
            packs=np.asarray(["p0", "p1"]),
            feature_names=np.asarray(["a", "b"]),
            metadata_json=np.array(json.dumps(["ood_cute"])),
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_cli.load_paired_dataset(nonmap_hidden_npz)

        # Pair-level metadata field (e.g. song_key) checked by firewall.
        pair_meta_hidden = tmp_p / "pair_meta_hidden.json"
        pair_meta_hidden.write_text(
            json.dumps(
                {
                    "pairs": [
                        {
                            "pack": "id_pack",
                            "song_key": "ood_multigenre/song1",
                            "win": {},
                            "lose": {},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_cli.load_paired_dataset(pair_meta_hidden)

        # Top-level non-pairs JSON metadata checked recursively by firewall (incl. scalars).
        top_meta_hidden = tmp_p / "top_meta_hidden.json"
        top_meta_hidden.write_text(
            json.dumps(
                {
                    "version": 1,
                    "notes": ["ok", "blind_mg_ood"],
                    "pairs": [{"pack": "id_pack", "win": {}, "lose": {}}],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_cli.load_paired_dataset(top_meta_hidden)

        # Symlink pointing into Blind OOD target is blocked via resolve().
        ood_dir = tmp_p / "ood_cute"
        ood_dir.mkdir()
        real_ood = ood_dir / "pairs.json"
        real_ood.write_text(
            json.dumps({"pairs": [{"pack": "p0", "win": {}, "lose": {}}]}),
            encoding="utf-8",
        )
        benign_link = tmp_p / "benign.json"
        benign_link.symlink_to(real_ood)
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_cli.load_paired_dataset(benign_link)

        # Direct train_pack_grouped_bt_cv enforces OOD firewall & n_folds >= 2.
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_cli.train_pack_grouped_bt_cv(
                np.ones((2, 2), dtype=np.float32),
                np.zeros((2, 2), dtype=np.float32),
                ("ood_cute", "id_pack"),
                ("a", "b"),
                [{"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 1.0}],
                [{"a": 0.0, "b": 0.0}, {"a": 0.0, "b": 0.0}],
                n_folds=2,
            )
        for bad_folds in (0, 1, -2, True, 2.5):
            with pytest.raises(ValueError, match="n_folds must be an integer >= 2"):
                bt_verifier_cli.train_pack_grouped_bt_cv(
                    np.ones((2, 2), dtype=np.float32),
                    np.zeros((2, 2), dtype=np.float32),
                    ("p0", "p1"),
                    ("a", "b"),
                    [{"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 1.0}],
                    [{"a": 0.0, "b": 0.0}, {"a": 0.0, "b": 0.0}],
                    n_folds=bad_folds,  # type: ignore[arg-type]
                )


def test_verifier_backward_compat_and_bt_hard_legality_guardrails() -> None:
    times = np.arange(8, dtype=np.float64) * 0.25
    beats = times * 2.0
    # Candidate 0: clean legal pattern, lower staircase rate (0.0).
    clean = np.asarray(
        [
            _code("1000"),
            _code("0001"),
            _code("0100"),
            _code("0010"),
            _code("1001"),
            _code("0100"),
            _code("0010"),
            _code("1000"),
        ],
        dtype=np.int64,
    )
    # Candidate 1: legal staircase pattern (higher generic_staircase_rate).
    stair = np.asarray(
        [
            _code("1000"),
            _code("0100"),
            _code("0010"),
            _code("0001"),
            _code("1000"),
            _code("0100"),
            _code("0010"),
            _code("0001"),
        ],
        dtype=np.int64,
    )
    # Candidate 2: staircase + hold violation.
    viol = stair.copy()
    viol[3] = _code("3000")
    # Candidate 3: staircase + 3-panel hand.
    hand = stair.copy()
    hand[2] = _code("1110")
    # Candidate 4: staircase + negative-beat sm tick collision.
    colliding_beats = np.array([-0.5, -0.5, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])

    # Default config (learned_verifier_path=None) stays bit-exact with Config E-F1.2.
    idx_def, sc_def = verifier.select_best_musicality_candidate(
        [(times, clean), (times, stair)],
        beats_per_candidate=[beats, beats],
    )
    assert idx_def == 0
    assert sc_def[0].sm_tick_collisions == 0

    # Config validation rejects bad learned_verifier_mode / uwo_lambda.
    with pytest.raises(ValueError, match="learned_verifier_mode"):
        verifier.MusicalityVerifierConfig(learned_verifier_mode="bad").validated()
    for bad_lam in (-0.1, float("nan"), True):
        with pytest.raises(ValueError, match="uwo_lambda"):
            verifier.MusicalityVerifierConfig(uwo_lambda=bad_lam).validated()

    # Build a BT ensemble that strongly prefers higher generic_staircase_rate.
    bt_prefer_stair = _build_linear_feature_ensemble("generic_staircase_rate", +10.0)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = pathlib.Path(tmp) / "bt_stair.pt"
        bt_verifier.save_bt_verifier(bt_prefer_stair, ckpt)

        cfg_bt = verifier.MusicalityVerifierConfig(
            best_of_n=5,
            learned_verifier_path=str(ckpt),
            learned_verifier_mode="uwo",
            uwo_lambda=0.5,
        )
        # Candidate 1 (legal staircase) beats 0 on BT reward, and beats 2 (viol),
        # 3 (hand), 4 (sm_tick_collisions) because hard legality masks hold strictly.
        idx_bt, sc_bt = verifier.select_best_musicality_candidate(
            [
                (times, clean),
                (times, stair),
                (times, viol),
                (times, hand),
                (times, stair),
            ],
            beats_per_candidate=[beats, beats, beats, beats, colliding_beats],
            config=cfg_bt,
        )
        assert idx_bt == 1
        assert sc_bt[0].guardrails_pass
        assert sc_bt[1].guardrails_pass
        assert sc_bt[1].score > sc_bt[0].score
        assert not sc_bt[2].guardrails_pass
        assert any("violations" in f for f in sc_bt[2].guardrail_failures)
        assert not sc_bt[3].guardrails_pass
        assert any("hands" in f for f in sc_bt[3].guardrail_failures)
        assert not sc_bt[4].guardrails_pass
        assert sc_bt[4].sm_tick_collisions >= 1
        assert any("sm_tick_collisions" in f for f in sc_bt[4].guardrail_failures)

        # Direct preloaded ensemble pass-through enforces ALL 3 hard legality gates
        # even when learned_verifier_path=None and soft/bool flags are disabled.
        idx_pre, sc_pre = verifier.select_best_musicality_candidate(
            [(times, clean), (times, stair), (times, stair)],
            beats_per_candidate=[beats, beats, colliding_beats],
            config=verifier.MusicalityVerifierConfig(
                best_of_n=3,
                learned_verifier_mode="wco",
                require_zero_violations=False,
                require_zero_hands=False,
                require_zero_sm_collisions=False,
            ),
            learned_verifier=bt_prefer_stair,
        )
        assert idx_pre == 1
        assert sc_pre[1].score > sc_pre[0].score
        assert not sc_pre[2].guardrails_pass
        assert any("sm_tick_collisions" in f for f in sc_pre[2].guardrail_failures)

        # Hard legality strictly outranks soft guardrails when BT verifier is active:
        # legal cand (1 soft failure: fast_jack) beats illegal cand (n_violations=1,
        # 0 soft failures) even though illegal cand has higher BT score.
        fast_t = np.arange(8, dtype=np.float64) * 0.10
        fast_beats = fast_t * 2.0
        legal_soft_fail = np.asarray(
            [
                _code("1000"),
                _code("1000"),
                _code("0100"),
                _code("0010"),
                _code("0001"),
                _code("0100"),
                _code("0010"),
                _code("0001"),
            ],
            dtype=np.int64,
        )
        illegal_no_soft = stair.copy()
        illegal_no_soft[3] = _code("3000")
        idx_hard, sc_hard = verifier.select_best_musicality_candidate(
            [(fast_t, legal_soft_fail), (times, illegal_no_soft)],
            beats_per_candidate=[fast_beats, beats],
            config=verifier.MusicalityVerifierConfig(
                best_of_n=2,
                learned_verifier_mode="uwo",
                max_fast_single_jack_pct=3.0,
                require_zero_violations=False,
            ),
            learned_verifier=bt_prefer_stair,
        )
        assert idx_hard == 0
        assert sc_hard[0].n_violations == 0
        assert sc_hard[1].n_violations == 1
        assert sc_hard[1].score > sc_hard[0].score


def test_best_of_n_rerank_learned_verifier_passthrough() -> None:
    mdl, exp = _build_tiny_itgpt()
    wrap_solo = arrow_models.SelectionArrowModelWrapper(model=mdl, experiment=exp)
    pre_solo = selection_audio.PreloadedSelectionAudio(
        sel_pair=(mdl, exp), sel_ens=None, song_audio=None, song_audio_map=None
    )
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 8.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0, 4.0, 6.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    onsets = np.arange(8, dtype=np.float64) * 0.25 + 0.5
    specs = [(onsets, "challenge", 10, 2.0)]
    ens = _build_linear_feature_ensemble("generic_staircase_rate", +5.0)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = pathlib.Path(tmp) / "bt_rerank.pt"
        bt_verifier.save_bt_verifier(ens, ckpt)

        wav_path = pathlib.Path(tmp) / "tone.wav"
        sr = 22050
        t_wav = np.arange(sr * 2, dtype=np.float64) / float(sr)
        pcm = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_wav) * 32767.0).astype("<i2")
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        # Load via path (loads once per pack) with real audio feature caching.
        cfg_path = verifier.MusicalityVerifierConfig(
            best_of_n=2,
            learned_verifier_path=str(ckpt),
            learned_verifier_mode="uwo",
            uwo_lambda=0.5,
        )
        out_path = best_of_n_rerank.decode_pack_with_best_of_n(
            specs,
            verifier_config=cfg_path,
            arrow_model=wrap_solo,
            audio_path=str(wav_path),
            bpm=120,
            beat_grid=grid,
            preloaded_audio=pre_solo,
            selection_greedy=False,
            selection_temperature=1.0,
            selection_top_p=0.95,
            compile_selection_step=False,
            seeds=[7],
        )
        assert len(out_path) == 1
        assert out_path[0][0].shape == onsets.shape

        # Preloaded ensemble pass-through matches path-loaded output bit-exactly.
        out_pre = best_of_n_rerank.decode_pack_with_best_of_n(
            specs,
            verifier_config=verifier.MusicalityVerifierConfig(
                best_of_n=2,
                learned_verifier_mode="uwo",
                uwo_lambda=0.5,
            ),
            learned_verifier=ens,
            arrow_model=wrap_solo,
            audio_path=str(wav_path),
            bpm=120,
            beat_grid=grid,
            preloaded_audio=pre_solo,
            selection_greedy=False,
            selection_temperature=1.0,
            selection_top_p=0.95,
            compile_selection_step=False,
            seeds=[7],
        )
        np.testing.assert_array_equal(out_path[0][0], out_pre[0][0])
        np.testing.assert_array_equal(out_path[0][1], out_pre[0][1])


def test_learned_verifier_validators_cache_and_zscore_blend(
    tmp_path: pathlib.Path,
) -> None:
    from stepcovnet.core import preset_validators

    # Zero-dependency validator edge cases.
    assert preset_validators.validate_learned_verifier_path(None) is None
    assert preset_validators.validate_learned_verifier_path("   ") is None
    assert preset_validators.validate_learned_verifier_path("  foo.pt ") == "foo.pt"
    with pytest.raises(ValueError, match="selection_learned_verifier_path"):
        preset_validators.validate_learned_verifier_path(123)
    for mode in ("uwo", "wco", "mean"):
        assert preset_validators.validate_learned_verifier_mode(mode) == mode
    for bad_mode in ("UWO", "bad", 1, None):
        with pytest.raises(ValueError, match="learned_verifier_mode"):
            preset_validators.validate_learned_verifier_mode(bad_mode)
    for good_blend in (0, 0.0, 0.25, 0.5, 1.0, np.float32(0.5)):
        assert (
            0.0 <= preset_validators.validate_learned_verifier_blend(good_blend) <= 1.0
        )
    for bad_blend in (
        True,
        np.True_,
        "0.5",
        None,
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
    ):
        with pytest.raises(ValueError, match="learned_verifier_blend"):
            preset_validators.validate_learned_verifier_blend(bad_blend)

    # _zscore_group_scores degenerate cases.
    np.testing.assert_array_equal(
        verifier._zscore_group_scores(np.array([5.0])), np.array([0.0])
    )
    np.testing.assert_array_equal(
        verifier._zscore_group_scores(np.array([5.0, float("-inf")])),
        np.array([0.0, float("-inf")]),
    )
    np.testing.assert_array_equal(
        verifier._zscore_group_scores(np.array([2.0, 2.0, float("-inf")])),
        np.array([0.0, 0.0, float("-inf")]),
    )
    z_mix = verifier._zscore_group_scores(np.array([1.0, 3.0, float("-inf")]))
    np.testing.assert_allclose(z_mix[:2], np.array([-1.0, 1.0]))
    assert z_mix[2] == float("-inf")

    # Caching reloads only when checkpoint stat changes, evicts stale entries,
    # enforces LRU cap, and returns a shallow metadata copy.
    ens_a = _build_linear_feature_ensemble("generic_staircase_rate", +10.0)
    ens_b = _build_linear_feature_ensemble("generic_staircase_rate", -10.0)
    ckpt = tmp_path / "bt_cached.pt"
    ckpt2 = tmp_path / "bt_cached_2.pt"
    bt_verifier.save_bt_verifier(ens_a, ckpt, metadata={"tag": "a"})
    bt_verifier.save_bt_verifier(ens_b, ckpt2, metadata={"tag": "b"})
    bt_verifier.clear_bt_verifier_cache()
    with mock.patch.object(
        bt_verifier,
        "load_bt_verifier",
        wraps=bt_verifier.load_bt_verifier,
        autospec=True,
    ) as spy_load:
        loaded1, meta1 = bt_verifier.load_bt_verifier_cached(ckpt, max_entries=1)
        meta1["tag"] = "mutated"
        loaded2, meta2 = bt_verifier.load_bt_verifier_cached(ckpt, max_entries=1)
        assert loaded1 is loaded2
        assert meta2["tag"] == "a"
        assert spy_load.call_count == 1
        # Rewrite with different size triggers stale-key eviction for same path.
        ens_b_big = bt_verifier.BTVerifierEnsemble(
            hidden_dim=ens_b.hidden_dim + 4, n_members=2
        )
        bt_verifier.save_bt_verifier(ens_b_big, ckpt, metadata={"tag": "big"})
        loaded3, meta3 = bt_verifier.load_bt_verifier_cached(ckpt, max_entries=1)
        assert loaded3 is not loaded1
        assert meta3["tag"] == "big"
        assert spy_load.call_count == 2
        assert len(bt_verifier._BT_VERIFIER_CACHE) == 1
        # Loading second path with max_entries=1 evicts first (LRU cap).
        loaded4, _ = bt_verifier.load_bt_verifier_cached(ckpt2, max_entries=1)
        assert loaded4 is not loaded3
        assert len(bt_verifier._BT_VERIFIER_CACHE) == 1
    bt_verifier.clear_bt_verifier_cache()

    # Overflow-safe feasible-only _zscore_group_scores (finite >1e155 would overflow (x-mu)**2).
    huge = np.array([0.5e308, 1.5e308, 1.7e308], dtype=np.float64)
    z_huge = verifier._zscore_group_scores(
        huge, feasible_mask=np.array([True, True, False], dtype=bool)
    )
    np.testing.assert_allclose(z_huge[:2], np.array([-1.0, 1.0]), atol=1e-12)
    assert np.isfinite(z_huge[2])
    # Fewer than 2 feasible candidates falls back to all finite candidates.
    z_fallback = verifier._zscore_group_scores(
        np.array([1.0, 3.0, 5.0]),
        feasible_mask=np.array([True, False, False], dtype=bool),
    )
    np.testing.assert_allclose(z_fallback[0], -z_fallback[2], atol=1e-12)
    # All-zero finite array yields zeros without division by zero.
    np.testing.assert_array_equal(
        verifier._zscore_group_scores(np.array([0.0, 0.0])), np.array([0.0, 0.0])
    )
    # Convex blend alpha in {0.0, 0.25, 0.75, 1.0} between linear (prefers clean) and BT (prefers stair).
    times = np.arange(8, dtype=np.float64) * 0.5
    beats = np.arange(8, dtype=np.float64)
    clean = np.asarray(
        [
            _code("1000"),
            _code("0001"),
            _code("0100"),
            _code("0010"),
            _code("1001"),
            _code("0100"),
            _code("0010"),
            _code("1000"),
        ],
        dtype=np.int64,
    )
    stair = np.asarray(
        [_code("1000"), _code("0100"), _code("0010"), _code("0001")] * 2,
        dtype=np.int64,
    )
    bt_verifier.save_bt_verifier(ens_a, ckpt)
    # blend=0.0 does zero disk I/O and matches path=None bit-exact (including sm_tick_collisions).
    colliding_beats = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    idx_lin, sc_lin = verifier.select_best_musicality_candidate(
        [(times, clean), (times, stair)],
        beats_per_candidate=[colliding_beats, beats],
    )
    with mock.patch.object(
        bt_verifier,
        "load_bt_verifier",
        side_effect=AssertionError("blend=0.0 must not load BT checkpoint"),
        autospec=True,
    ):
        idx_b0, sc_b0 = verifier.select_best_musicality_candidate(
            [(times, clean), (times, stair)],
            beats_per_candidate=[colliding_beats, beats],
            config=verifier.MusicalityVerifierConfig(
                learned_verifier_path=str(tmp_path / "does_not_exist.pt"),
                learned_verifier_blend=0.0,
            ),
        )
    assert idx_b0 == idx_lin == 0
    assert sc_b0[0].guardrails_pass == sc_lin[0].guardrails_pass
    np.testing.assert_allclose(
        [s.score for s in sc_b0], [s.score for s in sc_lin], atol=1e-12
    )
    idx_b1, sc_b1 = verifier.select_best_musicality_candidate(
        [(times, clean), (times, stair)],
        beats_per_candidate=[beats, beats],
        config=verifier.MusicalityVerifierConfig(
            learned_verifier_path=str(ckpt), learned_verifier_blend=1.0
        ),
    )
    assert idx_b1 == 1
    idx_b25, sc_b25 = verifier.select_best_musicality_candidate(
        [(times, clean), (times, stair)],
        beats_per_candidate=[beats, beats],
        config=verifier.MusicalityVerifierConfig(
            learned_verifier_path=str(ckpt), learned_verifier_blend=0.25
        ),
    )
    idx_b75, sc_b75 = verifier.select_best_musicality_candidate(
        [(times, clean), (times, stair)],
        beats_per_candidate=[beats, beats],
        config=verifier.MusicalityVerifierConfig(
            learned_verifier_path=str(ckpt), learned_verifier_blend=0.75
        ),
    )
    assert idx_b25 == 0
    assert idx_b75 == 1
    z_lin = verifier._zscore_group_scores(np.array([s.score for s in sc_lin]))
    z_bt = verifier._zscore_group_scores(np.array([s.score for s in sc_b1]))
    np.testing.assert_allclose(
        [s.score for s in sc_b25], 0.75 * z_lin + 0.25 * z_bt, atol=1e-12
    )
    np.testing.assert_allclose(
        [s.score for s in sc_b75], 0.25 * z_lin + 0.75 * z_bt, atol=1e-12
    )
    bt_verifier.clear_bt_verifier_cache()
