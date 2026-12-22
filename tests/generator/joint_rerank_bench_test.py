from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pytest

from stepcovnet.e2e_eval import ood_firewall
from stepcovnet.generator import joint_rerank_bench, joint_rerank_types


def test_load_cached_s1_probs_enforces_ood_firewall() -> None:
    with pytest.raises(ood_firewall.BlindOODFirewallError):
        joint_rerank_bench.load_cached_s1_probs("data/cute/s1_probs.npy")
    with pytest.raises(ood_firewall.BlindOODFirewallError):
        joint_rerank_bench.load_cached_s1_probs("experiments/mg_ood/probs.npz")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        arr = np.full((4, 48), 0.25, dtype=np.float32)
        npy_path = tmp / "id_allpad_s1.npy"
        np.save(npy_path, arr)
        loaded_npy = joint_rerank_bench.load_cached_s1_probs(npy_path)
        assert loaded_npy.shape == (4, 48)
        assert loaded_npy.dtype == np.float64

        npz_single = tmp / "id_single.npz"
        np.savez(npz_single, custom_probs=arr)
        assert joint_rerank_bench.load_cached_s1_probs(npz_single).shape == (4, 48)

        npz_named = tmp / "id_named.npz"
        np.savez(npz_named, onset_probs=arr, extra=arr)
        assert joint_rerank_bench.load_cached_s1_probs(npz_named).shape == (4, 48)

        npz_multi = tmp / "id_multi.npz"
        np.savez(npz_multi, a=arr, b=arr)
        with pytest.raises(ValueError, match="specify key"):
            joint_rerank_bench.load_cached_s1_probs(npz_multi)
        assert joint_rerank_bench.load_cached_s1_probs(npz_multi, key="b").shape == (
            4,
            48,
        )

        bad_path = tmp / "id_bad.txt"
        bad_path.write_text("x", encoding="utf-8")
        with pytest.raises(ValueError, match="unsupported"):
            joint_rerank_bench.load_cached_s1_probs(bad_path)


def test_benchmark_and_cli_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    probs = np.full((16, 48), 0.05, dtype=np.float32)
    probs[::2, 0] = 0.85
    probs[1, 12] = 0.45
    # Window with single ambiguous slot above threshold produces an empty candidate.
    probs_empty_cand = np.full((8, 48), 0.05, dtype=np.float32)
    probs_empty_cand[0, 0] = 0.55

    summary = joint_rerank_bench.benchmark_reranker(
        [probs, probs_empty_cand],
        config=joint_rerank_types.RerankConfig(max_candidates=4, top_m=2),
    )
    assert summary.n_charts == 2
    assert summary.total_illegal_holds == 0
    assert summary.sec_per_chart < 0.40

    with tempfile.TemporaryDirectory() as tmpdir:
        npy_path = pathlib.Path(tmpdir) / "id_allpad_sample.npy"
        np.save(npy_path, probs)
        rc = joint_rerank_bench.main(
            ["--s1-cache-path", str(npy_path), "--max-candidates", "4", "--top-m", "2"]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "illegal_holds=0" in out

    rc_syn = joint_rerank_bench.main(["--n-charts", "4", "--n-beats", "32"])
    assert rc_syn == 0
    syn_out = capsys.readouterr().out
    assert "charts=4" in syn_out
    assert "illegal_holds=0" in syn_out
