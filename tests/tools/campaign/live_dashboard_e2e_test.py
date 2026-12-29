from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

from tools.campaign import live_dashboard_e2e as lde


def _sample_e2e_json(
    score: float,
    *,
    per_song: object = None,
    guardrails: bool = True,
    started_utc: str = "2026-12-28T10:00:00Z",
) -> dict[str, object]:
    e2e: dict[str, object] = {
        "n_songs": 20,
        "n_charts": 40,
        "e2e_score": score,
        "ev_f1_20ms": score - 0.04,
        "ev_f1_50ms": score - 0.03,
        "matched_note_kind_acc": 0.78,
        "matched_k4_arrow_acc": 0.22,
        "arrow_dist_match": 0.99,
        "style_match": 0.98,
        "matched_hold_f1": 0.35,
        "matched_jump_f1": 0.30,
        "density_cal": 0.97,
        "density_ratio": 1.01,
        "n_violations": 0,
        "sm_tick_collisions": 0,
        "pack_monotonicity_rate": 1.0,
        "sec_per_chart": 0.55,
        "guardrails_pass": guardrails,
        "guardrail_failures": [] if guardrails else ["violations"],
        "worst_songs": [{"song_key": "p/s1", "e2e_score": 0.72, "ev_f1_20ms": 0.68}],
    }
    if per_song is not None:
        e2e["per_song"] = per_song
    return {"run_name": "test_run", "started_utc": started_utc, "modes": {"e2e": e2e}}


class LiveDashboardE2ETest(unittest.TestCase):
    def test_firewall_and_suite_inference(self) -> None:
        self.assertTrue(lde.is_blind_ood_name("ood_fraxtil_cute_v4"))
        self.assertTrue(lde.is_blind_ood_name("blind_mg_ood"))
        self.assertTrue(lde.is_blind_ood_name("sweet_arrows_v3"))
        self.assertTrue(lde.is_blind_ood_name("eval_e2e_sweet3.json"))
        self.assertTrue(lde.is_blind_ood_name("experiments/e2e/ood_pack/eval_e2e.json"))
        self.assertTrue(lde.is_blind_ood_name("experiments/e2e/run1/ood_eval.json"))
        self.assertTrue(lde.is_blind_ood_name("experiments/e2e/ood/eval_e2e.json"))
        self.assertTrue(lde.is_blind_ood_name("experiments/e2e/eval.ood.json"))
        self.assertFalse(lde.is_blind_ood_name("e2e_cand_id_mg"))
        self.assertFalse(
            lde.is_blind_ood_name("experiments/e2e/good_run/eval_e2e.json")
        )

        self.assertEqual(lde.infer_suite_name("ood_test"), "ood")
        self.assertEqual(lde.infer_suite_name("baseline_fast_20261217/allpad"), "fast")
        self.assertEqual(lde.infer_suite_name("e2e_cand_id_mg"), "id_mg")
        self.assertEqual(lde.infer_suite_name("e2e_cand_allpad"), "allpad")
        self.assertEqual(lde.infer_suite_name("e2e_custom"), "general")

    def test_load_e2e_reports_diff_and_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.assertEqual(lde.load_e2e_reports(root)["reports"], [])
            self.assertEqual(lde.load_meta_reports(root), [])

            base_p = root / "experiments" / "e2e" / "baseline_head" / "e2e_id_mg.json"
            base_p.parent.mkdir(parents=True)
            base_p.write_text(
                json.dumps(
                    _sample_e2e_json(
                        0.9000,
                        started_utc="2026-12-28T09:00:00Z",
                        per_song={
                            "pack/song_a": {
                                "ev_f1_20ms": 0.85,
                                "matched_note_kind_acc": 0.75,
                                "n_violations": 0,
                                "is_ok": True,
                            },
                            "pack/song_b": {
                                "e2e_score": 0.91,
                                "ev_f1_20ms": 0.88,
                                "matched_hold_f1": 0.40,
                            },
                            "bad_entry": "not_a_dict",
                        },
                    )
                ),
                encoding="utf-8",
            )

            cand_p = root / "_tmp" / "e2e_cand_id_mg.json"
            cand_p.parent.mkdir(parents=True)
            cand_p.write_text(
                json.dumps(
                    _sample_e2e_json(
                        0.9050,
                        started_utc="2026-12-28T11:00:00Z",
                        per_song=[
                            "ignore_me",
                            {"no_key": 1},
                            {
                                "song_key": "pack/song_a",
                                "e2e_score": 0.87,
                                "ev_f1_20ms": 0.89,
                                "matched_note_kind_acc": 0.76,
                            },
                            {
                                "song_key": "pack/song_b",
                                "e2e_score": 0.89,
                                "ev_f1_20ms": 0.86,
                                "matched_hold_f1": 0.32,
                            },
                        ],
                    )
                ),
                encoding="utf-8",
            )

            # General suite without explicit baseline + Blind OOD report + invalid files
            gen_p = root / "experiments" / "e2e" / "wave_custom" / "eval_e2e.json"
            gen_p.parent.mkdir(parents=True)
            gen_p.write_text(json.dumps(_sample_e2e_json(0.9100)), encoding="utf-8")

            ood_p = (
                root / "experiments" / "e2e" / "ood_fraxtil_cute_x" / "eval_e2e.json"
            )
            ood_p.parent.mkdir(parents=True)
            ood_p.write_text(json.dumps(_sample_e2e_json(0.8950)), encoding="utf-8")

            for ood_rel in (
                "experiments/e2e/ood_pack/eval_e2e.json",
                "experiments/e2e/run1/ood_eval.json",
                "experiments/e2e/ood/eval_e2e.json",
                "experiments/e2e/eval_ood.v2/eval_e2e.json",
                "_tmp/e2e_cand_ood.json",
            ):
                op = root / ood_rel
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_text(json.dumps(_sample_e2e_json(0.8910)), encoding="utf-8")
            self.assertTrue(lde.is_blind_ood_name("_tmp/e2e_cand_ood.json"))
            self.assertTrue(
                lde.is_blind_ood_name("experiments/e2e/eval_ood.v2/eval_e2e.json")
            )
            self.assertFalse(
                lde.is_blind_ood_name("experiments/e2e/good_run/eval_e2e.json")
            )

            bad_p = root / "_tmp" / "e2e_bad.json"
            bad_p.write_text("{bad", encoding="utf-8")
            not_dict_p = root / "_tmp" / "e2e_list.json"
            not_dict_p.write_text("[]", encoding="utf-8")
            empty_modes = root / "_tmp" / "e2e_empty.json"
            empty_modes.write_text(
                json.dumps(
                    {
                        "modes": {
                            "e2e": "bad",
                            "bad_agg": {"aggregate": "not_dict"},
                            "other": {"x": 1, "note": "str_ignored", "per_song": 123},
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(
                lde.load_e2e_report_file(
                    empty_modes, root, kind="candidate", include_per_song=True
                )
            )
            self.assertEqual(lde._extract_per_song_map(123), {})

            bundle = lde.load_e2e_reports(root, max_reports=10)
            self.assertEqual(len(bundle["id_reports"]), 3)
            self.assertEqual(len(bundle["ood_reports"]), 6)
            self.assertTrue(all(not r["is_ood"] for r in bundle["trajectory"]))
            self.assertNotIn("ood", bundle["baselines_by_suite"])
            self.assertIn("id_mg", bundle["baselines_by_suite"])
            self.assertIn("general", bundle["baselines_by_suite"])

            # Respect max_reports cap
            capped = lde.load_e2e_reports(root, max_reports=1)
            self.assertEqual(len(capped["reports"]), 1)

            # Diff computation
            diff = lde.compute_e2e_diff(
                root,
                "experiments/e2e/baseline_head/e2e_id_mg.json",
                "_tmp/e2e_cand_id_mg.json",
            )
            self.assertIsNotNone(diff)
            assert diff is not None
            self.assertEqual(diff["summary"]["matched_songs"], 2)
            self.assertEqual(diff["summary"]["wins"], 1)
            self.assertEqual(diff["summary"]["losses"], 1)
            self.assertAlmostEqual(diff["summary"]["e2e_delta_bps"], 50.0)
            self.assertEqual(diff["per_song_diffs"][0]["song_key"], "pack/song_b")
            self.assertIn("Hold", diff["per_song_diffs"][0]["driver"])

            # Invalid diff paths & traversal rejected
            self.assertIsNone(
                lde.compute_e2e_diff(root, "../x.json", "_tmp/e2e_cand_id_mg.json")
            )
            self.assertIsNone(
                lde.compute_e2e_diff(root, "/abs.json", "_tmp/e2e_cand_id_mg.json")
            )
            self.assertIsNone(
                lde.compute_e2e_diff(root, "missing.json", "_tmp/e2e_cand_id_mg.json")
            )
            self.assertIsNone(
                lde.compute_e2e_diff(
                    root, "_tmp/e2e_bad.json", "_tmp/e2e_cand_id_mg.json"
                )
            )

            # Symlink escape rejected
            outside = pathlib.Path(tempfile.gettempdir()) / "stepcovnet_e2e_escape.json"
            outside.write_text(json.dumps(_sample_e2e_json(0.9)), encoding="utf-8")
            try:
                esc_link = root / "_tmp" / "escape_e2e.json"
                esc_link.symlink_to(outside)
                self.assertIsNone(
                    lde.compute_e2e_diff(
                        root, "_tmp/escape_e2e.json", "_tmp/e2e_cand_id_mg.json"
                    )
                )
            finally:
                outside.unlink(missing_ok=True)

            with tempfile.TemporaryDirectory() as ext_tmp:
                ext_e2e = pathlib.Path(ext_tmp) / "ext_e2e"
                (ext_e2e / "base_dir").mkdir(parents=True)
                (ext_e2e / "base_dir" / "eval_e2e.json").write_text(
                    json.dumps(_sample_e2e_json(0.9)), encoding="utf-8"
                )
                sym_repo = pathlib.Path(ext_tmp) / "sym_repo"
                (sym_repo / "experiments").mkdir(parents=True)
                (sym_repo / "experiments" / "e2e").symlink_to(ext_e2e)
                res_sym = lde.compute_e2e_diff(
                    sym_repo,
                    "experiments/e2e/base_dir/eval_e2e.json",
                    "experiments/e2e/base_dir/eval_e2e.json",
                )
                self.assertIsNotNone(res_sym)
                self.assertIsNone(lde._resolve_repo_json(sym_repo / "no_e2e", "x.json"))
                self.assertIsNone(lde._resolve_repo_json(sym_repo, "a\x00b.json"))
                self.assertEqual(lde._safe_mtime(sym_repo / "vanished.json"), 0.0)
                with mock.patch.object(
                    pathlib.Path,
                    "resolve",
                    side_effect=OSError("stat fail"),
                    autospec=True,
                ):
                    self.assertIsNone(lde._resolve_repo_json(sym_repo, "x.json"))

            # MetaStacker OOF reports
            meta_dir = root / "experiments" / "meta"
            meta_dir.mkdir(parents=True)
            (meta_dir / "ms_v1_oof.json").write_text(
                json.dumps(
                    {
                        "best_epoch": 8,
                        "base_metrics": {"nll": 0.74},
                        "oof_metrics": {
                            "nll": 0.72,
                            "top1_acc": 0.86,
                            "hold_acc": 0.79,
                        },
                        "delta_nll": -0.02,
                        "model_names": ["m0", "m1"],
                    }
                ),
                encoding="utf-8",
            )
            (meta_dir / "bad_oof.json").write_text("{bad", encoding="utf-8")
            (meta_dir / "list_oof.json").write_text("[1,2]", encoding="utf-8")
            metas = lde.load_meta_reports(root)
            self.assertEqual(len(metas), 1)
            self.assertEqual(metas[0]["best_epoch"], 8)
            self.assertAlmostEqual(metas[0]["oof_nll"], 0.72)


if __name__ == "__main__":
    unittest.main()
