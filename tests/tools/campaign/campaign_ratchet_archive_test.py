from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

import pytest

from tools.campaign import (
    campaign_ratchet,
    campaign_ratchet_archive,
    campaign_ratchet_types,
)


@pytest.mark.parametrize(
    "metric_name",
    [
        "cute",
        "ood_cute",
        "cute_e2e",
        "sweet_arrows",
        "sweet_arrows_e2e",
        "sweet3",
        "sweet3_e2e",
        "mg_ood",
        "blind_mg_ood_198",
        "ood",
        "id_ood",
        "sweetArrows",
        "mgOod",
        "eval_e2e_multigenre",
        "ood_multigenre",
        "cute100",
        "ood198",
        "sweet_3",
        "mg_198",
        "sweetarrows",
        "mgood",
        "blind_mg",
        "blind_suite",
    ],
)
def test_blind_ood_firewall_rejects_inner_metrics_and_axes(metric_name: str) -> None:
    archive = campaign_ratchet_archive.create_empty_archive()
    campaign_ratchet_archive.add_node(
        archive,
        run_id="root",
        status="kept",
        metrics={"id_allpad": 0.915},
    )
    assert campaign_ratchet_archive.is_blind_ood_metric(metric_name)
    with pytest.raises(ValueError, match="Blind OOD"):
        campaign_ratchet_archive.add_node(
            archive,
            run_id="bad_node",
            parent_id="root",
            metrics={"id_allpad": 0.916, metric_name: 0.92},
        )
    with pytest.raises(ValueError, match="Blind OOD"):
        campaign_ratchet_archive.pick_parent(archive, target_axis=metric_name)


@pytest.mark.parametrize(
    "metric_name", ["good_metric", "mood_score", "id_allpad", "id_mg134"]
)
def test_blind_ood_firewall_allows_non_ood_substrings(metric_name: str) -> None:
    assert not campaign_ratchet_archive.is_blind_ood_metric(metric_name)
    archive = campaign_ratchet_archive.create_empty_archive()
    node = campaign_ratchet_archive.add_node(
        archive,
        run_id="ok",
        metrics={metric_name: 0.85},
    )
    assert node["metrics"][metric_name] == 0.85


@pytest.mark.parametrize(
    ("sec", "expected"),
    [(None, "unknown"), (0.4, "fast"), (1.0, "med"), (2.49, "med"), (2.5, "slow")],
)
def test_latency_bucket(sec: float | None, expected: str) -> None:
    assert campaign_ratchet_archive.latency_bucket(sec) == expected


class CampaignRatchetArchiveTest(unittest.TestCase):
    def test_schema_validation_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "archive.json"
            empty = campaign_ratchet_archive.load_archive(path)
            self.assertEqual(
                empty["schema_version"], campaign_ratchet_types.ARCHIVE_SCHEMA_VERSION
            )
            self.assertEqual(empty["nodes"], [])
            campaign_ratchet_archive.add_node(
                empty,
                run_id="n0",
                hypothesis="baseline",
                axis_family="base",
                status="kept",
                metrics={"id_allpad": 0.915, "id_mg134": 0.850},
            )
            saved = campaign_ratchet_archive.save_archive(empty, path)
            self.assertTrue(saved.exists())
            reloaded = campaign_ratchet_archive.load_archive(path)
            self.assertEqual(len(reloaded["nodes"]), 1)
            self.assertEqual(len(reloaded["elites"]), 1)

            path.write_text(json.dumps({"schema_version": 99, "nodes": []}), "utf-8")
            with self.assertRaisesRegex(ValueError, "schema_version"):
                campaign_ratchet_archive.load_archive(path)

            path.write_text("[]", "utf-8")
            with self.assertRaisesRegex(ValueError, "must be an object"):
                campaign_ratchet_archive.load_archive(path)

            path.write_text(json.dumps({"schema_version": 1, "nodes": {}}), "utf-8")
            with self.assertRaisesRegex(ValueError, "must be a list"):
                campaign_ratchet_archive.load_archive(path)

            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "nodes": [{"run_id": "bad", "metrics": {"cute100": 0.91}}],
                    }
                ),
                "utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Blind OOD"):
                campaign_ratchet_archive.load_archive(path)

    def test_add_node_immutability_and_parent_constraints(self) -> None:
        archive = campaign_ratchet_archive.create_empty_archive()
        with self.assertRaisesRegex(ValueError, "non-empty"):
            campaign_ratchet_archive.add_node(archive, run_id="  ")
        with self.assertRaisesRegex(ValueError, "Invalid status"):
            campaign_ratchet_archive.add_node(archive, run_id="a", status="bogus")
        with self.assertRaisesRegex(ValueError, "own parent"):
            campaign_ratchet_archive.add_node(archive, run_id="a", parent_id="a")
        with self.assertRaisesRegex(ValueError, "not found"):
            campaign_ratchet_archive.add_node(archive, run_id="a", parent_id="missing")
        with self.assertRaisesRegex(ValueError, "outer_promotion_gate"):
            campaign_ratchet_archive.add_node(
                archive,
                run_id="a",
                outer_promotion_metrics={"cute": 0.91},
            )
        with self.assertRaisesRegex(ValueError, "numeric"):
            campaign_ratchet_archive.add_node(
                archive, run_id="a", metrics={"id_allpad": True}
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            campaign_ratchet_archive.add_node(
                archive, run_id="a", metrics={"id_allpad": float("nan")}
            )

        campaign_ratchet_archive.add_node(
            archive,
            run_id="root",
            parent_id="EXT-20261214-01",
            allow_external_parent=True,
            metrics={"id_allpad": 0.915, "hold_f1": 0.38},
        )
        with self.assertRaisesRegex(ValueError, "Duplicate run_id"):
            campaign_ratchet_archive.add_node(archive, run_id="root")

        campaign_ratchet_archive.add_node(
            archive, run_id="child_1", parent_id="root", status="kept"
        )
        campaign_ratchet_archive.add_node(
            archive,
            run_id="child_2",
            parent_id="root",
            status="falsified",
            failure_reason="overfit train loss",
        )
        self.assertEqual(archive["nodes"][0]["children_count"], 2)

    def test_outer_promotion_gate_segregates_ood_from_selection(self) -> None:
        archive = campaign_ratchet_archive.create_empty_archive()
        n_high = campaign_ratchet_archive.add_node(
            archive,
            run_id="inner_strong",
            status="promoted",
            metrics={"id_allpad": 0.9165, "cute": 0.80, "sweet3": 0.80},
            outer_promotion_gate=True,
            outer_promotion_metrics={"mg_ood": 0.79},
        )
        campaign_ratchet_archive.add_node(
            archive,
            run_id="inner_weak",
            status="kept",
            metrics={"id_allpad": 0.9120, "cute": 0.99, "sweet3": 0.99},
            outer_promotion_gate=True,
        )
        self.assertNotIn("cute", n_high["metrics"])
        self.assertEqual(n_high["outer_promotion_metrics"]["cute"], 0.80)
        self.assertEqual(n_high["outer_promotion_metrics"]["mg_ood"], 0.79)

        # Even if a tampered JSON puts Blind OOD keys directly into metrics,
        # scoring and cell keys must ignore them completely.
        archive["nodes"][1]["metrics"]["ood"] = 999.0
        picked = campaign_ratchet_archive.pick_parent(
            archive, target_axis="id_allpad", exploration_c=0.0
        )
        self.assertEqual(picked["run_id"], "inner_strong")
        self.assertNotIn("ood", picked["metrics"])
        self.assertNotIn(
            "ood",
            campaign_ratchet_archive.cell_key_for_node(archive["nodes"][1]),
        )

    def test_map_elites_preserves_stepping_stones_and_excludes_falsified(self) -> None:
        archive = campaign_ratchet_archive.create_empty_archive()
        campaign_ratchet_archive.add_node(
            archive,
            run_id="allpad_champ",
            axis_family="triad",
            status="promoted",
            metrics={
                "id_allpad": 0.9160,
                "id_mg134": 0.8540,
                "hold_f1": 0.38,
                "jump_f1": 0.31,
                "sec_per_chart_decode": 1.8,
            },
        )
        campaign_ratchet_archive.add_node(
            archive,
            run_id="hold_specialist",
            axis_family="hold_head",
            status="stepping_stone",
            metrics={
                "id_allpad": 0.9140,
                "id_mg134": 0.8510,
                "hold_f1": 0.44,
                "jump_f1": 0.30,
                "sec_per_chart_decode": 0.8,
            },
        )
        campaign_ratchet_archive.add_node(
            archive,
            run_id="dead_end",
            axis_family="bad_axis",
            status="falsified",
            metrics={"id_allpad": 0.9999, "hold_f1": 0.99},
            failure_reason="broke playability",
        )
        elites = campaign_ratchet_archive.compute_map_elites(archive)
        self.assertEqual(set(elites.values()), {"allpad_champ", "hold_specialist"})

        pick_hold = campaign_ratchet_archive.pick_parent(
            archive, target_axis="hold_f1", exploration_c=0.0
        )
        self.assertEqual(pick_hold["run_id"], "hold_specialist")

        pick_fast = campaign_ratchet_archive.pick_parent(
            archive, target_axis="sec_per_chart_decode", exploration_c=0.0
        )
        self.assertEqual(pick_fast["run_id"], "hold_specialist")

        pick_id = campaign_ratchet_archive.pick_parent(
            archive, target_axis="id_allpad", exploration_c=0.0
        )
        self.assertEqual(pick_id["run_id"], "allpad_champ")

    def test_exploration_c_changes_parent_selection_and_sibling_failures(self) -> None:
        archive = campaign_ratchet_archive.create_empty_archive()
        campaign_ratchet_archive.add_node(
            archive,
            run_id="busy_parent",
            axis_family="overexplored",
            status="kept",
            metrics={"id_allpad": 0.9165},
        )
        campaign_ratchet_archive.add_node(
            archive,
            run_id="fresh_parent",
            axis_family="novel_axis",
            status="stepping_stone",
            metrics={"id_allpad": 0.9145},
        )
        for i in range(4):
            campaign_ratchet_archive.add_node(
                archive,
                run_id=f"busy_child_{i}",
                parent_id="busy_parent",
                axis_family="overexplored",
                status="falsified",
                failure_reason=f"dead end {i}",
            )

        low_c = campaign_ratchet_archive.pick_parent(
            archive, target_axis="id_allpad", exploration_c=0.0
        )
        high_c = campaign_ratchet_archive.pick_parent(
            archive, target_axis="id_allpad", exploration_c=2.5
        )
        self.assertEqual(low_c["run_id"], "busy_parent")
        self.assertEqual(low_c["sibling_failures"]["n_falsified"], 4)
        self.assertIn("dead end 0", low_c["sibling_failures"]["summary_text"])
        self.assertEqual(high_c["run_id"], "fresh_parent")
        self.assertEqual(high_c["sibling_failures"]["n_falsified"], 0)

        with self.assertRaisesRegex(ValueError, "exploration_c"):
            campaign_ratchet_archive.pick_parent(archive, exploration_c=-0.1)

        empty_summary = campaign_ratchet_archive.summarize_sibling_failures(
            archive, None
        )
        self.assertEqual(empty_summary["n_falsified"], 0)

        only_falsified = campaign_ratchet_archive.create_empty_archive()
        campaign_ratchet_archive.add_node(
            only_falsified, run_id="dead", status="falsified"
        )
        with self.assertRaisesRegex(ValueError, "No eligible"):
            campaign_ratchet_archive.pick_parent(only_falsified)

    def test_summary_and_markdown_rendering(self) -> None:
        archive = campaign_ratchet_archive.create_empty_archive()
        campaign_ratchet_archive.add_node(
            archive,
            run_id="r1",
            axis_family="tri_ssl",
            status="stepping_stone",
            metrics={"id_allpad": 0.916, "hold_f1": 0.41},
        )
        summary = campaign_ratchet_archive.summarize_archive(archive)
        self.assertEqual(summary["n_nodes"], 1)
        self.assertEqual(summary["axis_elites"]["hold_f1"]["run_id"], "r1")
        md = campaign_ratchet_archive.format_archive_summary(summary)
        self.assertIn("Campaign Lineage Archive", md)
        self.assertIn("`hold_f1`", md)

    def test_ieee754_cell_boundary_and_composite_no_missing_inversion(self) -> None:
        ck = campaign_ratchet_archive.cell_key_for_node(
            {"metrics": {"id_allpad": 0.086}}
        )
        self.assertIn("allpad=0.0860", ck)

        archive = campaign_ratchet_archive.create_empty_archive()
        campaign_ratchet_archive.add_node(
            archive,
            run_id="more_eval_better",
            axis_family="tri_ssl",
            status="stepping_stone",
            metrics={"id_allpad": 0.91641, "hold_f1": 0.38488, "jump_f1": 0.32109},
        )
        campaign_ratchet_archive.add_node(
            archive,
            run_id="less_eval_worse",
            axis_family="tri_ssl",
            status="stepping_stone",
            metrics={"id_allpad": 0.91607},
        )
        picked = campaign_ratchet_archive.pick_parent(
            archive, target_axis="composite", exploration_c=0.0
        )
        self.assertEqual(picked["run_id"], "more_eval_better")

        # Unknown target_axis must raise instead of silently falling back.
        with self.assertRaisesRegex(ValueError, "Unknown target_axis"):
            campaign_ratchet_archive.pick_parent(archive, target_axis="not_an_axis")

        # Missing-axis node (0.0) must not beat evaluated node with axis_norm == 0.0.
        campaign_ratchet_archive.add_node(
            archive,
            run_id="hold_min_measured",
            axis_family="hold_axis",
            status="kept",
            metrics={"id_allpad": 0.9100, "hold_f1": 0.20},
        )
        pick_hold = campaign_ratchet_archive.pick_parent(
            archive, target_axis="hold_f1", exploration_c=0.0
        )
        self.assertEqual(pick_hold["run_id"], "more_eval_better")
        # Stale stored children_count must be ignored in favor of live parent links.
        archive["nodes"][0]["children_count"] = 999
        pick_live = campaign_ratchet_archive.pick_parent(
            archive, target_axis="hold_f1", exploration_c=0.5
        )
        self.assertEqual(pick_live["children_count"], 0)
        self.assertEqual(pick_live["run_id"], "more_eval_better")

    def test_backfill_from_exp_fixture_and_repo_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = pathlib.Path(tmp)
            exp1 = exp_dir / "EXP-20261218-01.md"
            exp1.write_text(
                "\n".join(
                    [
                        "---",
                        "stage_tag: model + train",
                        "question: Does unreg Tri-SSL help?",
                        "status: FALSIFIED (stopped)",
                        "outcome: AllPAD `0.91589 → 0.91565`; MG 134v `0.84997` HoldF1 `0.37571` JumpF1 `0.31907`; OOD Cute `0.99999`, Sweet3 `0.99999`",
                        "---",
                        "# EXP-20261218-01: Tri-SSL test",
                        "- **Date:** 2026-12-18 02:58:00",
                        "- **Parent:** [EXP-20261217-01](../2026-12-17/EXP-20261217-01.md)",
                        "| baseline_row | MG 134v `0.99900` HoldF1 `0.99900` |",
                    ]
                ),
                encoding="utf-8",
            )
            archive = campaign_ratchet_archive.backfill_from_exp([exp_dir])
            self.assertEqual(len(archive["nodes"]), 1)
            node = archive["nodes"][0]
            self.assertEqual(node["run_id"], "EXP-20261218-01")
            self.assertEqual(node["status"], "falsified")
            self.assertEqual(node["axis_family"], "tri_ssl")
            self.assertAlmostEqual(node["metrics"]["id_allpad"], 0.91565)
            self.assertAlmostEqual(node["metrics"]["id_mg134"], 0.84997)
            self.assertAlmostEqual(node["metrics"]["hold_f1"], 0.37571)
            self.assertNotIn("0.99999", node["failure_reason"])
            for k in node["metrics"]:
                self.assertFalse(campaign_ratchet_archive.is_blind_ood_metric(k))

            # Idempotent on re-run
            campaign_ratchet_archive.backfill_from_exp([exp_dir], archive=archive)
            self.assertEqual(len(archive["nodes"]), 1)

        real_archive = campaign_ratchet_archive.backfill_from_exp()
        self.assertGreaterEqual(len(real_archive["nodes"]), 6)
        by_id = {n["run_id"]: n for n in real_archive["nodes"]}
        for node in real_archive["nodes"]:
            for k in node["metrics"]:
                self.assertFalse(campaign_ratchet_archive.is_blind_ood_metric(k))
            low_reason = node["failure_reason"].lower()
            for tok in ("cute", "sweet3", "mg ood", "blind mg", "0.88620", "ood"):
                self.assertNotIn(tok, low_reason, f"{node['run_id']}: {low_reason}")
        # Verify baseline rows from body tables are NOT misattributed to candidates.
        self.assertNotIn("id_mg134", by_id["EXP-20261218-01"]["metrics"])
        self.assertNotIn("hold_f1", by_id["EXP-20261218-02"]["metrics"])
        self.assertNotIn("jump_f1", by_id["EXP-20261218-02"]["metrics"])

    def test_cli_via_campaign_ratchet_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arch_path = pathlib.Path(tmp) / "cli_archive.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = campaign_ratchet.main(
                    [
                        "add-node",
                        "--archive",
                        str(arch_path),
                        "--run-id",
                        "cli_root",
                        "--axis-family",
                        "tri_ssl",
                        "--status",
                        "kept",
                        "--metric",
                        "id_allpad=0.9155",
                        "--metric",
                        "hold_f1=0.39",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["run_id"], "cli_root")

            with self.assertRaisesRegex(ValueError, "Blind OOD"):
                campaign_ratchet.main(
                    [
                        "add-node",
                        "--archive",
                        str(arch_path),
                        "--run-id",
                        "cli_bad",
                        "--parent-id",
                        "cli_root",
                        "--metric",
                        "cute=0.91",
                    ]
                )

            pick_buf = io.StringIO()
            with contextlib.redirect_stdout(pick_buf):
                rc = campaign_ratchet.main(
                    [
                        "pick-parent",
                        "--archive",
                        str(arch_path),
                        "--target-axis",
                        "hold_f1",
                        "--exploration-c",
                        "0.5",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(pick_buf.getvalue())["run_id"], "cli_root")

            sum_buf = io.StringIO()
            with contextlib.redirect_stdout(sum_buf):
                rc = campaign_ratchet.main(
                    ["summary", "--archive", str(arch_path), "--format", "json"]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(sum_buf.getvalue())["n_nodes"], 1)

            bf_path = pathlib.Path(tmp) / "bf_archive.json"
            bf_buf = io.StringIO()
            with contextlib.redirect_stdout(bf_buf):
                rc = campaign_ratchet.main(
                    ["backfill-from-exp", "--archive", str(bf_path)]
                )
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(json.loads(bf_buf.getvalue())["n_nodes"], 6)

            # Extra archive & types branch coverage.
            arch_e = campaign_ratchet_archive.create_empty_archive()
            campaign_ratchet_archive.add_node(
                arch_e,
                run_id="r_none",
                status="kept",
                metrics={"id_allpad": 0.9, "hold_f1": None},
                outer_promotion_gate=True,
                outer_promotion_metrics={"ood_cute": 0.8, "empty": None},
            )
            self.assertEqual(campaign_ratchet_archive._minmax({}), {})
            campaign_ratchet_archive.add_node(
                arch_e, run_id="r_worse", status="kept", metrics={"id_allpad": 0.5}
            )
            self.assertEqual(
                campaign_ratchet_archive.summarize_archive(arch_e)["n_nodes"], 2
            )
            with self.assertRaisesRegex(ValueError, "key=value"):
                campaign_ratchet.main(
                    [
                        "add-node",
                        "--archive",
                        str(arch_path),
                        "--run-id",
                        "badm",
                        "--metric",
                        "noeq",
                    ]
                )
            # Types helpers: as_dict, coerce_finite_float error, safe_inner_metrics error,
            # node_composite_score without bounds, redact_ood_clauses, parse_iso_utc edges.
            ct = campaign_ratchet_archive.campaign_ratchet_types
            rec_e = ct.E2eRunRecord(
                run_name="r",
                cohort="allpad",
                started_utc="",
                sort_key=("", 0.0, "r"),
                report_path="p",
                e2e_score=0.9,
                ev_f1_20ms=0.8,
                matched_note_kind_acc=0.7,
                matched_k4_arrow_acc=0.2,
                matched_hold_f1=0.3,
                density_cal=1.0,
                sec_per_chart_decode=1.0,
                guardrails_pass=True,
                eval_perf_status="PASS",
            )
            self.assertNotIn("sort_key", rec_e.as_dict())
            rec_t = ct.TrainPerfRecord(
                run_name="r",
                log_path="l",
                accelerator="gpu",
                stage="s",
                gpu_name="L4",
                steady_s_ep=10.0,
                gpu_util_pct=90.0,
                status="PASS",
                clean_compile=True,
                sort_key=(0, "r"),
            )
            self.assertNotIn("sort_key", rec_t.as_dict())
            with self.assertRaisesRegex(ValueError, "must be numeric"):
                ct.coerce_finite_float("k", "abc")
            self.assertEqual(
                ct.safe_inner_metrics(
                    {
                        "metrics": {
                            "id_allpad": "bad",
                            "hold_f1": 0.5,
                            "jump_f1": float("nan"),
                        }
                    }
                ),
                {"hold_f1": 0.5},
            )
            self.assertGreater(
                ct.node_composite_score({"metrics": {"id_allpad": 0.9}}, None), 0.0
            )
            self.assertIsNone(ct.parse_iso_utc(""))
            self.assertIsNone(ct.parse_iso_utc("not-a-date"))
            self.assertIsNotNone(ct.parse_iso_utc("2026-12-01T12:00:00"))
            self.assertEqual(
                ct.format_archive_summary(
                    {
                        "schema_version": 1,
                        "n_nodes": 0,
                        "n_elite_cells": 0,
                        "status_counts": {},
                        "axis_family_counts": {},
                        "axis_elites": {},
                    }
                ).count("Archive"),
                1,
            )
            self.assertEqual(
                ct.redact_ood_clauses("good detail; OOD Cute 0.99"), "good detail"
            )
            self.assertEqual(ct.redact_ood_clauses("OOD Cute 0.99"), "")
