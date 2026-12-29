from __future__ import annotations

import pathlib
import tempfile
import unittest

from tools.campaign import live_dashboard_experiments as ldx


class LiveDashboardExperimentsTest(unittest.TestCase):
    def test_infer_stage_from_text_and_parse_experiment_log(self) -> None:
        self.assertEqual(ldx.infer_stage_from_text("Stage-2A bi_conformer"), "stage2a")
        self.assertEqual(ldx.infer_stage_from_text("Stage-1 onset Beat-HMM"), "stage1")
        self.assertEqual(ldx.infer_stage_from_text("MetaStacker OOF NLL"), "meta")
        self.assertEqual(ldx.infer_stage_from_text("Best-of-8 Verifier"), "verifier")
        self.assertEqual(ldx.infer_stage_from_text("Stage-2 k4_ddcl"), "stage2b")
        self.assertEqual(ldx.infer_stage_from_text("general pipeline note"), "pipeline")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            empty = ldx.parse_experiment_log(root)
            self.assertEqual(empty["verified_laws"], [])

            doc = root / "docs" / "research" / "EXPERIMENT_LOG.md"
            doc.parent.mkdir(parents=True)
            doc.write_text(
                "\n".join(
                    [
                        "# Experiment log",
                        "## Current phase",
                        "**Updated:** 2026-12-28",
                        "**Standalone bold note without colon**",
                        "**Status:** All presets clean",
                        "## Verified findings",
                        "### Verified ML laws",
                        "- **Stage-1 Beat-HMM:** Lifts [EXP-1](a.md) `evF1`",
                        "- Plain bullet without bold",
                        "### Falsified hypotheses (do not repeat)",
                        "- **Stage-2 OMAR-RQ:** Regresses NLL",
                        "## Other section",
                        "- ignored",
                        "## Experiment index",
                        "| ID | Stage tag | Question | Status | One-line outcome |",
                        "| -- | -- | -- | -- | -- |",
                        "| [EXP-1](x.md) | model | Stage-1 test | PROMOTED win | +10b |",
                        "| [EXP-2](y.md) | post | Stage-2A test | FALSIFIED | -5b |",
                        "| [EXP-3](z.md) | eval | Verifier test | IN PROGRESS | running |",
                    ]
                ),
                encoding="utf-8",
            )
            parsed = ldx.parse_experiment_log(root)
            self.assertEqual(parsed["current_phase"]["updated"], "2026-12-28")
            self.assertEqual(len(parsed["verified_laws"]), 2)
            self.assertEqual(len(parsed["falsified"]), 1)
            self.assertEqual(
                [r["status"] for r in parsed["index_rows"]],
                ["verified", "falsified", "logged"],
            )

    def test_derive_pipeline_stages_and_experiment_explorer(self) -> None:
        exp_log = {
            "verified_laws": [{"title": "Law1", "detail": "d1", "stage": "stage1"}],
            "falsified": [{"title": "Fal1", "detail": "d2", "stage": "stage2b"}],
        }
        training_runs = [
            {
                "id": "r1",
                "run_name": "s1_run_active",
                "stage": "stage1",
                "status": "RUNNING",
                "source": "Colab GPU",
                "epochs": [{"ep": 5, "total": 20}],
                "best_val_loss": 0.12,
                "overtrain": {"flag": True, "label": "Best @ Ep 2/20"},
            },
            {
                "id": "r2",
                "run_name": "task_b_stage2a_bi_conformer_hpss88_autocap",
                "stage": "stage2a",
                "status": "DONE",
                "source": "Local GPU",
                "epochs": [{"ep": 10, "total": 10}],
                "best_val_loss": 0.3737,
                "overtrain": {
                    "flag": True,
                    "label": "Best @ Ep 6/20 · 70% overfit tail",
                },
            },
            {
                "id": "r3",
                "run_name": "k4_no_loss",
                "stage": "stage2b",
                "status": "DONE",
                "source": "Pulled",
                "epochs": [],
                "best_val_loss": None,
            },
        ]
        swarm = {
            "plan": {
                "threads": [{"title": "Verifier reranker", "goal": "Audit Best-of-8"}],
                "tasks": {"lane-gpu": "Train s1_axial"},
            }
        }
        stages_e2e = ldx.derive_pipeline_stages(
            training_runs=training_runs,
            e2e_reports=[{"e2e_score": 0.914, "guardrails_pass": True}],
            meta_reports=[],
            exp_log=exp_log,
            swarm=swarm,
            recent_commits=["abc123 Stage-1 fix"],
        )
        by_id = {s["id"]: s for s in stages_e2e}
        self.assertEqual(by_id["stage1"]["status"], "ACTIVE")
        self.assertEqual(by_id["stage2a"]["status"], "READY")
        self.assertTrue(by_id["stage2a"]["overtrain_flag"])
        self.assertIn("best 0.3737", by_id["stage2a"]["headline"])
        self.assertIn("BiConformer", by_id["stage2a"]["headline"])
        self.assertEqual(by_id["stage2b"]["status"], "READY")
        self.assertEqual(by_id["meta"]["status"], "VERIFIED")
        self.assertEqual(by_id["verifier"]["status"], "READY")

        # Meta fallback to meta_reports & verifier IDLE when no threads
        stages_meta = ldx.derive_pipeline_stages(
            training_runs=[],
            e2e_reports=[],
            meta_reports=[{"oof_nll": 0.721}],
            exp_log={"verified_laws": [], "falsified": []},
            swarm={},
            recent_commits=[],
        )
        m_by_id = {s["id"]: s for s in stages_meta}
        self.assertEqual(m_by_id["meta"]["status"], "VERIFIED")
        self.assertIn("0.72100", m_by_id["meta"]["headline"])
        self.assertEqual(m_by_id["verifier"]["status"], "IDLE")

        items = ldx.build_experiment_explorer(
            training_runs=training_runs,
            e2e_bundle={
                "id_reports": [
                    {
                        "id": "e1",
                        "label": "cand_id_mg",
                        "suite": "id_mg",
                        "e2e_score": 0.915,
                        "delta_bps": 12.5,
                        "n_songs": 29,
                        "guardrails_pass": True,
                    }
                ]
            },
            exp_log=exp_log,
            swarm=swarm,
        )
        statuses = {it["status"] for it in items}
        self.assertEqual(
            statuses, {"running", "logged", "verified", "falsified", "queued"}
        )

        # Non-dict plan.tasks branch
        items_no_tasks = ldx.build_experiment_explorer(
            training_runs=[],
            e2e_bundle={"id_reports": []},
            exp_log={"verified_laws": [], "falsified": []},
            swarm={"plan": {"tasks": ["not_a_dict"]}},
        )
        self.assertEqual(items_no_tasks, [])


if __name__ == "__main__":
    unittest.main()
