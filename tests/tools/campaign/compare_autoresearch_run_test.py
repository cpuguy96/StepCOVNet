from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from tools.campaign import compare_autoresearch_run


class CompareAutoresearchRunTest(unittest.TestCase):
    def test_render_markdown_handles_empty_burn_before(self) -> None:
        burn_after = {
            "eq_per_hr": 2_500_000.0,
            "calls_per_hr": 12.0,
            "fresh_in_per_hr": 1_000_000.0,
            "cache_read_per_hr": 4_000_000.0,
            "cache_hit_pct": 80.0,
            "output_per_hr": 50_000.0,
            "lane_avg_ctx_med": 40_000.0,
            "analyst_avg_ctx": 30_000.0,
            "watcher_share_pct": 10.0,
            "poll_calls": 2,
            "burn_warns": 0,
        }
        telemetry = {
            "exp_count": 1,
            "latest_exp": "EXP-1",
            "note_count": 0,
            "latest_note": "-",
            "stage1_train_logs": 0,
            "perf_audit_pass": 0,
            "zero_recompile_runs": 0,
            "median_epoch_gpu_s": None,
            "active_colab_vms": 0,
            "active_vm_files": [],
        }
        md = compare_autoresearch_run._render_markdown(
            baseline={"tag": "Arm 1"},
            stage1={},
            burn_before={},
            burn_after=burn_after,
            telemetry=telemetry,
        )
        self.assertIn("**Weighted Token Burn (`eq/hr`)** | `-` | **`2.50M/hr`**", md)
        self.assertIn(
            "**Watcher Share (`monitor`+`perf-watch`)** | `-` | **`10.0%`**", md
        )

    def test_ev20ms_prefers_none_micro_event_f1_over_drop_zeros(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            grounding_path = root / "grounding.json"
            grounding_payload = {
                "event_f1_drop_zeros": 0.65,
                "slot_f1_drop_shuffle": 0.40,
                "conditions": {
                    "none": {
                        "micro_event_f1": 0.85,
                        "slot_f1_at_05": 0.90,
                        "slot_f1_max": 0.91,
                        "slot_fp": 10,
                        "slot_fn": 12,
                    },
                    "zeros": {"micro_event_f1": 0.20, "n_pred": 5},
                },
            }
            grounding_path.write_text(json.dumps(grounding_payload), encoding="utf-8")
            soups_dir = root / "soups"
            soups_dir.mkdir()
            (soups_dir / "soup_best_blend_hmm.json").write_text(
                json.dumps(grounding_payload), encoding="utf-8"
            )

            baseline = compare_autoresearch_run._load_arm1_baseline(
                grounding_path,
                root / "missing_cal.json",
                root / "missing_lat.json",
                root / "missing_exp.md",
            )
            stage1 = compare_autoresearch_run._collect_stage1_best(root)

        self.assertAlmostEqual(float(baseline["ev20ms"]), 0.85)
        self.assertAlmostEqual(float(stage1["best_soup"]["ev20ms"]), 0.85)

    def test_main_baseline_collect_burn_telemetry_and_outputs(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            ground = root / "ground.json"
            ground.write_text(
                json.dumps(
                    {
                        "slot_f1_drop_shuffle": 0.4,
                        "conditions": {
                            "none": {"micro_event_f1": 0.8, "slot_f1_at_05": 0.85},
                            "zeros": {"n_pred": 0},
                        },
                    }
                ),
                encoding="utf-8",
            )
            cal = root / "cal.json"
            cal.write_text(
                json.dumps(
                    {
                        "models": {
                            "abl1_holdcal": {
                                "94v": {
                                    "f1_05": 0.82,
                                    "err": 100,
                                    "intro_f1": 0.7,
                                    "subdiv": {
                                        "16th_off": {"f1": 0.6},
                                        "24th": {"f1": 0.5},
                                    },
                                },
                                "clean": {"f1_05": 0.84},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            lat = root / "lat.json"
            lat.write_text(
                json.dumps(
                    {
                        "n_params": 1000,
                        "gpu_end_to_end_ms_per_chart": 10.0,
                        "cpu_end_to_end_ms_per_chart": 50.0,
                    }
                ),
                encoding="utf-8",
            )
            exp01 = root / "exp01.md"
            exp01.write_text("ECE from `0.0123`\n", encoding="utf-8")

            forensics = root / "forensics"
            forensics.mkdir()
            (forensics / "bad_score_report.json").write_text("[]", encoding="utf-8")
            (forensics / "run1_score_report.json").write_text(
                json.dumps(
                    {
                        "tag": "run1_2",
                        "solo": [
                            {"tag": "0.5(pair)", "f1_05": 0.99},
                            {"tag": "solo_a", "f1_05": 0.88, "err": 50, "ece": 0.01},
                            {"tag": "solo_a+OOF_bias", "f1_05": 0.89},
                        ],
                        "oof": [
                            {"tag": "skip_me", "f1_05": 0.99},
                            {
                                "tag": "ens_OOF:a",
                                "f1_05": 0.91,
                                "err": 40,
                                "ece": 0.009,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            burn_b = root / "burn_before.json"
            burn_a = root / "burn_after.json"
            burn_payload = {
                "totals": {
                    "eq_per_hr": 2_000_000.0,
                    "calls_per_hr": 10.0,
                    "fresh_in_per_hr": 500_000.0,
                    "cache_read_per_hr": 1_500_000.0,
                    "output_per_hr": 20_000.0,
                    "cache_hit_pct": 75.0,
                },
                "by_agent": {
                    "lane-1": {"avg_ctx": 40_000, "poll_calls": 1},
                    "analyst": {"avg_ctx": 30_000},
                    "monitor": {"eq_per_hr": 100_000.0},
                },
                "warnings": ["w1"],
            }
            burn_b.write_text(json.dumps(burn_payload), encoding="utf-8")
            burn_a.write_text(json.dumps(burn_payload), encoding="utf-8")

            exps = root / "exps"
            exps.mkdir()
            (exps / "EXP-20261203-01.md").write_text("x", encoding="utf-8")
            notes = root / "notes"
            notes.mkdir()
            (notes / "NOTE-20261203-01.md").write_text("x", encoding="utf-8")

            out_md = root / "out" / "score.md"
            out_json = root / "out" / "score.json"
            with (
                mock.patch.object(
                    compare_autoresearch_run, "DEFAULT_BASELINE_GROUNDING", ground
                ),
                mock.patch.object(
                    compare_autoresearch_run, "DEFAULT_BASELINE_CAL_REPORT", cal
                ),
                mock.patch.object(
                    compare_autoresearch_run, "DEFAULT_BASELINE_LATENCY", lat
                ),
                mock.patch.object(
                    compare_autoresearch_run, "DEFAULT_BASELINE_EXP01", exp01
                ),
                mock.patch.object(
                    compare_autoresearch_run, "DEFAULT_EXPERIMENTS_DIR", exps
                ),
                mock.patch.object(compare_autoresearch_run, "DEFAULT_NOTES_DIR", notes),
            ):
                rc = compare_autoresearch_run.main(
                    [
                        "--forensics-dir",
                        str(forensics),
                        "--burn-before",
                        str(burn_b),
                        "--burn-after",
                        str(burn_a),
                        "--out-md",
                        str(out_md),
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_md.is_file())
            self.assertTrue(out_json.is_file())
            self.assertIn("solo_a", out_md.read_text(encoding="utf-8"))

            # Cover _enrich_solo_grounding, _collect_campaign_telemetry logs/VMs, and remaining branches.
            self.assertEqual(compare_autoresearch_run._fmt_float(None), "-")
            compare_autoresearch_run._enrich_solo_grounding({})
            exp_no_ece = root / "exp_no_ece.md"
            exp_no_ece.write_text("no ece here\n", encoding="utf-8")
            base_no_ece = compare_autoresearch_run._load_arm1_baseline(
                root / "missing.json",
                root / "missing.json",
                root / "missing.json",
                exp_no_ece,
            )
            self.assertNotIn("ece", base_no_ece)

            (forensics / "run2_score_report.json").write_text(
                json.dumps(
                    {
                        "tag": "run2",
                        "solo": [
                            {"tag": "solo_low", "f1_05": 0.1},
                            {"tag": "solo_low+OOF_bias", "f1_05": 0.1},
                        ],
                        "oof": [{"tag": "ens_OOF:low", "f1_05": 0.1}],
                    }
                ),
                encoding="utf-8",
            )
            soups = forensics / "soups"
            soups.mkdir()
            gr_hi = {
                "conditions": {"none": {"slot_f1_at_05": 0.9}, "zeros": {"n_pred": 0}},
                "slot_f1_drop_shuffle": 0.5,
            }
            gr_lo = {
                "conditions": {"none": {"slot_f1_at_05": 0.2}, "zeros": {"n_pred": 0}},
                "slot_f1_drop_shuffle": 0.1,
            }
            (soups / "a_best_blend_hmm.json").write_text(
                json.dumps(gr_hi), encoding="utf-8"
            )
            (soups / "b_best_blend_hmm.json").write_text(
                json.dumps(gr_lo), encoding="utf-8"
            )
            s1 = compare_autoresearch_run._collect_stage1_best(forensics)
            self.assertEqual(s1["best_soup"]["tag"], "a_best_blend_hmm")

            import os

            old_cwd = pathlib.Path.cwd()
            fake_run = root / "experiments" / "colab" / "stage1_run1_2"
            fake_run.mkdir(parents=True)
            (fake_run / "eval_val_grounding_best_slot_f1.json").write_text(
                json.dumps(gr_hi), encoding="utf-8"
            )
            (fake_run / "train.log").write_text(
                "[ep 001/002] tr_loss=1.0 val_loss=0.9 (10.0s gpu=10.0s)\n",
                encoding="utf-8",
            )
            fake_bad = root / "experiments" / "colab" / "stage1_bad"
            fake_bad.mkdir(parents=True)
            (fake_bad / "train.log").write_text("", encoding="utf-8")
            fake_err = root / "experiments" / "colab" / "stage1_err"
            fake_err.mkdir(parents=True)
            (fake_err / "train.log").write_text("", encoding="utf-8")
            fake_empty_run = root / "experiments" / "colab" / "stage1_nogr"
            fake_empty_run.mkdir(parents=True)
            fake_models = root / "models_wsl" / "ddc"
            fake_models.mkdir(parents=True)
            fake_pers = root / "fake_pers"
            fake_pers.mkdir()
            p_run = fake_pers / "d.json"
            p_run.write_text('{"status":"running"}', encoding="utf-8")
            os.utime(p_run, (2000, 2000))
            p_stop_a = fake_pers / "a.json"
            p_stop_a.write_text('{"status":"stopped"}', encoding="utf-8")
            os.utime(p_stop_a, (3000, 3000))

            fake_tmp = root / "fake_tmp"
            fake_tmp.mkdir()
            l_a = fake_tmp / "colab_a.json"
            l_a.write_text('{"status":"running"}', encoding="utf-8")
            os.utime(l_a, (1000, 1000))
            (fake_tmp / "colab_b.json").write_text("{bad", encoding="utf-8")
            (fake_tmp / "colab_c.json").write_text(
                '{"status":"done"}', encoding="utf-8"
            )
            orig_path_cls = pathlib.Path
            try:
                os.chdir(root)
                solo_item: dict[str, object] = {"run_tag": "run1_2"}
                compare_autoresearch_run._enrich_solo_grounding(solo_item)
                self.assertEqual(solo_item["delta_shuf"], 0.5)
                solo_miss: dict[str, object] = {"run_tag": "nogr"}
                compare_autoresearch_run._enrich_solo_grounding(solo_miss)
                self.assertNotIn("delta_shuf", solo_miss)

                def _path_side_effect(*args: object) -> pathlib.Path:
                    if args == ("/tmp",):
                        return fake_tmp
                    return orig_path_cls(*args)  # type: ignore[arg-type]

                with (
                    mock.patch.object(
                        compare_autoresearch_run.audit_train_log_perf,
                        "audit_train_log_perf",
                        side_effect=[
                            {
                                "steady_epochs": 1,
                                "status": "PASS",
                                "median_steady_gpu_s": 5.0,
                            },
                            RuntimeError("boom"),
                            {
                                "steady_epochs": 0,
                                "status": "PASS",
                                "median_steady_gpu_s": 0.0,
                            },
                        ],
                        autospec=True,
                    ),
                    mock.patch.object(
                        compare_autoresearch_run.common,
                        "default_colab_state_dir",
                        return_value=fake_pers,
                        autospec=True,
                    ),
                    mock.patch.object(
                        compare_autoresearch_run.pathlib,
                        "Path",
                        side_effect=_path_side_effect,
                        autospec=True,
                    ),
                ):
                    tel = compare_autoresearch_run._collect_campaign_telemetry(
                        exps, notes, "EXP-20261203"
                    )
                self.assertEqual(tel["active_colab_vms"], 1)
                self.assertEqual(tel["active_vm_files"], ["d.json"])
                self.assertEqual(tel["perf_audit_pass"], 1)

                # Exercise missing experiments/colab and models_wsl/ddc branches deterministically.
                empty_cwd = root / "empty_cwd"
                empty_cwd.mkdir()
                os.chdir(empty_cwd)
                solo_empty: dict[str, object] = {"run_tag": "missing_dir_run"}
                compare_autoresearch_run._enrich_solo_grounding(solo_empty)
                self.assertNotIn("delta_shuf", solo_empty)
                with (
                    mock.patch.object(
                        compare_autoresearch_run.common,
                        "default_colab_state_dir",
                        return_value=root / "missing_pers",
                        autospec=True,
                    ),
                    mock.patch.object(
                        compare_autoresearch_run.pathlib,
                        "Path",
                        side_effect=_path_side_effect,
                        autospec=True,
                    ),
                ):
                    tel_empty = compare_autoresearch_run._collect_campaign_telemetry(
                        exps, notes, "EXP-20261203"
                    )
                self.assertEqual(tel_empty["stage1_train_logs"], 0)
            finally:
                os.chdir(old_cwd)

            # Exercise both live audit_window success and FileNotFoundError fallback when --burn-after is omitted.
            with mock.patch.object(
                compare_autoresearch_run.audit_swarm_burn,
                "audit_window",
                return_value=burn_payload,
                autospec=True,
            ):
                rc_ok = compare_autoresearch_run.main(
                    [
                        "--forensics-dir",
                        str(forensics),
                        "--burn-before",
                        str(burn_b),
                        "--coordinator-id",
                        "cid-1",
                    ]
                )
            self.assertEqual(rc_ok, 0)

            with mock.patch.object(
                compare_autoresearch_run.audit_swarm_burn,
                "audit_window",
                side_effect=FileNotFoundError("no brain"),
                autospec=True,
            ):
                empty_forensics = root / "empty_forensics"
                empty_forensics.mkdir()
                rc2 = compare_autoresearch_run.main(
                    [
                        "--forensics-dir",
                        str(empty_forensics),
                        "--burn-before",
                        str(root / "missing.json"),
                        "--coordinator-id",
                        "cid-1",
                    ]
                )
            self.assertEqual(rc2, 0)


if __name__ == "__main__":
    unittest.main()
