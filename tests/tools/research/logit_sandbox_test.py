from __future__ import annotations

import pathlib
import tempfile
import types

import numpy as np
import pytest
from scipy import special

from stepcovnet.stage2 import constants
from tools.research import logit_sandbox, logit_sandbox_io


def test_build_report_champion_parity_and_markdown() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        rng = np.random.default_rng(3)
        charts = [
            types.SimpleNamespace(
                song_key="pack_a/song_1",
                n_steps=20,
                arrow_codes=rng.integers(0, 10, size=20, dtype=np.int64),
                density=0.25,
            ),
            types.SimpleNamespace(
                song_key="pack_a/song_2",
                n_steps=24,
                arrow_codes=rng.integers(0, 10, size=24, dtype=np.int64),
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
        direct = logit_sandbox.evaluate_stage2_predictions(cache, champ_w)

        s1_dir = tmp / "_s1_cache"
        (s1_dir / "onsets").mkdir(parents=True)
        (s1_dir / "onsets" / "a.npy").write_bytes(b"")
        summary = logit_sandbox.inspect_stage1_dir(s1_dir)
        assert summary["exists"] is True
        assert summary["subdirs"]["onsets"] == 1
        assert summary["has_per_model_logits"] is False

        report = logit_sandbox.build_sandbox_report(
            cache, n_folds=2, champion_path=champ_json, stage1_dir_summary=summary
        )
        assert report["schema_version"] == 1
        assert report["outer_promotion_gate"] is False
        assert report["champion_parity"]["champion_metrics"]["nll"] == pytest.approx(
            direct["nll"], abs=1e-9
        )
        assert report["champion_parity"]["partial_match"] is False
        assert report["champion_parity"]["champion_model_count"] == 2
        dup_json = tmp / "dup_champ.json"
        dup_json.write_text(
            '{"stage2": {"models": ['
            f'{{"path": "models/{name_a}/a.pt", "weight": 0.5}}, '
            f'{{"path": "models/{name_a}/b.pt", "weight": 0.5}}'
            "]}}",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Duplicate champion"):
            logit_sandbox.load_champion_stage2_weights(dup_json, cache.model_names)
        md = logit_sandbox.render_markdown_report(report)
        assert "# Logit Sandbox Report" in md
        assert "Champion Weight Parity" in md
        assert "Pareto" in md
        # Missing stage1 dir, unmatched champion model, stage1_cache included, no_low_density_steps md.
        assert logit_sandbox.inspect_stage1_dir(tmp / "no_s1_dir")["exists"] is False
        unmatched_champ = tmp / "unmatched_champ.json"
        unmatched_champ.write_text(
            '{"stage2": {"models": [{"path": "models/other/a.pt", "weight": 1.0}]}}',
            encoding="utf-8",
        )
        s1_c = logit_sandbox_io.Stage1Cache(
            model_names=("s1_m0",),
            onset_probs=np.full((1, len(cache.targets)), 0.5),
            onset_targets=np.zeros(len(cache.targets), dtype=np.float64),
            song_ids=cache.song_ids,
        )
        rep2 = logit_sandbox.build_sandbox_report(
            cache, n_folds=2, champion_path=unmatched_champ, stage1_cache=s1_c
        )
        assert rep2["champion_parity"] is None
        assert "stage1_blend_cv" in rep2
        rep2["low_eff_td_calibration"] = {
            "max_eff_td": 0.5,
            "status": "no_low_density_steps",
        }
        md2 = logit_sandbox.render_markdown_report(rep2)
        assert "Status: no_low_density_steps" in md2
        rep_no_champ = logit_sandbox.build_sandbox_report(
            cache, n_folds=2, champion_path=tmp / "missing_champ.json"
        )
        assert rep_no_champ["champion_parity"] is None
