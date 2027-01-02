from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from tools.agent import (
    agent_eval_prompts,
    agent_eval_scoring,
    agent_eval_validation,
)
from tools.agent import eval_agent_setup as eval_mod


class EvalAgentSetupCliValidationTest(unittest.TestCase):
    def test_eval_agent_setup_cli_subcommands_and_validation_edges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # render-catalog (markdown + json), list-suites (text + json), validate (empty + ok + invalid).
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(eval_mod.main(["render-catalog"]), 0)
                self.assertEqual(
                    eval_mod.main(["render-catalog", "--format", "json"]), 0
                )
                self.assertEqual(eval_mod.main(["list-suites"]), 0)
                self.assertEqual(eval_mod.main(["list-suites", "--format", "json"]), 0)

            empty_s = root / "empty_suite.json"
            with (
                mock.patch.object(
                    eval_mod, "discover_suites", return_value=[], autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(eval_mod.main(["validate"]), 0)
                self.assertEqual(
                    eval_mod.main(["score", "--predictions", str(empty_s)]), 1
                )

            # Invalid JSON root (not dict) raises ValueError.
            list_json = root / "list.json"
            list_json.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                agent_eval_validation.load_json(list_json)

            # Rule/skill validation edge branches.
            rules = root / ".agents" / "rules"
            revals = rules / "evals"
            skills = root / ".agents" / "skills"
            revals.mkdir(parents=True)
            skills.mkdir(parents=True)
            (rules / "README.md").write_text("# skip\n", encoding="utf-8")
            (rules / "r.md").write_text(
                "---\ndescription: d\ntrigger: model_decision\n---\n", encoding="utf-8"
            )
            bad_rule_suite = revals / "bad_rule.json"
            bad_rule_suite.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "owner": "r.md",
                        "owner_type": "rule",
                        "trigger_cases": [
                            "not-dict",
                            {},
                            {"id": "t1", "prompt": "", "expected_rules": "bad"},
                        ],
                        "behavior_cases": [
                            "not-dict",
                            {},
                            {
                                "id": "t1",
                                "target": "r.md",
                                "prompt": "",
                                "eval_mode": "bogus",
                                "context_preamble": 123,
                                "must_contain_regex": "not-list",
                            },
                            {"id": "b_empty", "target": "r.md", "prompt": "hi"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            errs = agent_eval_validation.validate_local_suites(
                [root / "missing.json", bad_rule_suite],
                rules_dir=rules,
                skills_dir=skills,
                rule_evals_dir=revals,
            )
            self.assertTrue(any("Missing eval suite file" in e for e in errs))
            self.assertTrue(any("schema_version must be 1" in e for e in errs))
            self.assertTrue(any("does not match filename" in e for e in errs))
            self.assertTrue(any("invalid eval_mode" in e for e in errs))
            self.assertTrue(any("at least one deterministic check" in e for e in errs))
            self.assertTrue(any("must be a list" in e for e in errs))

            # Empty list-valued suite + unknown owner_type + unknown rule + skill dir mismatch + check_all_coverage empty.
            bad2 = root / "bad2.json"
            bad2.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "unknown.md",
                        "owner_type": "rule",
                        "trigger_cases": "bad",
                        "behavior_cases": "bad",
                    }
                ),
                encoding="utf-8",
            )
            errs2 = agent_eval_validation.validate_local_suites(
                [bad2], rules_dir=rules, skills_dir=skills, rule_evals_dir=revals
            )
            self.assertTrue(any("unknown owner rule" in e for e in errs2))
            bad3 = root / "bad3.json"
            bad3.write_text(
                json.dumps({"schema_version": 1, "owner": "x", "owner_type": "other"}),
                encoding="utf-8",
            )
            self.assertTrue(
                any(
                    "owner_type must be" in e
                    for e in agent_eval_validation.validate_local_suites(
                        [bad3],
                        rules_dir=rules,
                        skills_dir=skills,
                        rule_evals_dir=revals,
                    )
                )
            )
            # validate CLI ok + invalid branches, score CLI invalid suite branch.
            with (
                mock.patch.object(
                    eval_mod, "discover_suites", return_value=[bad2], autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(eval_mod.main(["validate"]), 1)
                self.assertEqual(
                    eval_mod.main(["score", "--predictions", str(bad2)]), 1
                )
            good_rule_suite = revals / "r.json"
            good_rule_suite.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "r.md",
                        "owner_type": "rule",
                        "trigger_cases": [
                            {"id": "tr1", "prompt": "p", "expected_rules": ["r.md"]}
                        ],
                        "behavior_cases": [],
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    eval_mod,
                    "discover_suites",
                    return_value=[good_rule_suite],
                    autospec=True,
                ),
                mock.patch.object(eval_mod, "RULES_DIR", rules),
                mock.patch.object(eval_mod, "SKILLS_DIR", skills),
                mock.patch.object(eval_mod, "RULE_EVALS_DIR", revals),
                mock.patch.object(eval_mod.agent_eval_validation, "RULES_DIR", rules),
                mock.patch.object(eval_mod.agent_eval_validation, "SKILLS_DIR", skills),
                mock.patch.object(
                    eval_mod.agent_eval_validation, "RULE_EVALS_DIR", revals
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(eval_mod.main(["validate"]), 0)

            # Empty rules/skills dirs for check_all_coverage.
            empty_r = root / "er"
            empty_s = root / "es"
            empty_r.mkdir()
            empty_s.mkdir()
            self.assertEqual(
                agent_eval_validation.validate_local_suites(
                    [], rules_dir=empty_r, skills_dir=empty_s, check_all_coverage=True
                ),
                ["No local eval suite files found"],
            )
            self.assertEqual(
                agent_eval_validation.load_live_catalog(
                    rules_dir=empty_r, skills_dir=empty_s
                ),
                {"rules": [], "skills": []},
            )
            self.assertEqual(
                agent_eval_validation.load_always_on_rules_markdown(rules_dir=empty_r),
                "",
            )
            self.assertEqual(
                agent_eval_validation.discover_suites(
                    rule="r.md", rule_evals_dir=revals
                ),
                [revals / "r.json"],
            )

            # Scoring edge cases: missing_any, missing_regex, rubric missing/failed, diff new_passed/still_failing, failed behavior md.
            beh = agent_eval_scoring._score_behavior_case(
                {
                    "id": "b1",
                    "must_contain_any": [["alpha"]],
                    "must_contain_regex": ["beta"],
                    "rubric": ["crit1", "crit2"],
                },
                {
                    "response": "nothing",
                    "commands": [],
                    "rubric_results": [
                        {"criterion": "other", "passed": False, "reason": "nope"}
                    ],
                },
            )
            self.assertFalse(beh["passed"])
            self.assertTrue(any("missing any" in f for f in beh["failures"]))
            self.assertTrue(any("missing regex" in f for f in beh["failures"]))
            self.assertTrue(any("rubric failed" in f for f in beh["failures"]))
            self.assertTrue(any("rubric missing" in f for f in beh["failures"]))
            diff = agent_eval_scoring.diff_reports(
                {
                    "tag": "b",
                    "triggers": {
                        "f1": 0.0,
                        "pass_rate": 0.0,
                        "cases": [{"id": "c1", "passed": False}],
                    },
                    "behavior": {"pass_rate": 0.0, "cases": []},
                },
                {
                    "tag": "c",
                    "triggers": {
                        "f1": 0.5,
                        "pass_rate": 0.5,
                        "cases": [
                            {"id": "c1", "passed": False},
                            {"id": "c2", "passed": True},
                        ],
                    },
                    "behavior": {"pass_rate": 0.0, "cases": []},
                },
            )
            self.assertEqual(diff["still_failing"], ["triggers:c1"])
            self.assertEqual(diff["new_passed"], ["triggers:c2"])
            md = agent_eval_scoring.format_report_markdown(
                {
                    "tag": "",
                    "triggers": {
                        "evaluated": 0,
                        "passed": 0,
                        "pass_rate": 0.0,
                        "f1": 0.0,
                        "precision": 1.0,
                        "recall": 1.0,
                        "negative_fp_cases": 0,
                        "negative_total": 0,
                        "cases": [],
                    },
                    "behavior": {
                        "evaluated": 1,
                        "passed": 0,
                        "pass_rate": 0.0,
                        "cases": [beh],
                    },
                }
            )
            self.assertIn("## Failed behavior cases", md)

            # Prompt builder edge cases: blind_only skipping standard & case_ids filter.
            b_suite = root / "bp.json"
            b_suite.write_text(
                json.dumps(
                    {
                        "behavior_cases": [
                            {"id": "std", "eval_mode": "standard", "prompt": "s"},
                            {
                                "id": "skip",
                                "eval_mode": "blind_pressure",
                                "prompt": "x",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            bundle = agent_eval_prompts.build_prompt_bundle(
                [b_suite],
                {"rules": [], "skills": []},
                "",
                mode="behavior",
                case_ids={"std"},
                blind_only=True,
            )
            self.assertEqual(bundle["behavior_prompts"], [])

            # attach-telemetry bad --grader-case and --grader-transcript-map.
            preds_p = root / "preds.json"
            preds_p.write_text(
                json.dumps({"trigger_predictions": {}, "behavior_predictions": {}}),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    eval_mod.main(
                        [
                            "attach-telemetry",
                            "--predictions",
                            str(preds_p),
                            "--grader-case",
                            "noeq",
                        ]
                    ),
                    1,
                )
            tp = root / "t.jsonl"
            tp.write_text("", encoding="utf-8")
            gmap = root / "gmap.json"
            gmap.write_text(json.dumps({}), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    eval_mod.main(
                        [
                            "attach-telemetry",
                            "--predictions",
                            str(preds_p),
                            "--grader-transcript-map",
                            str(gmap),
                        ]
                    ),
                    1,
                )
            with (
                mock.patch.object(
                    eval_mod.agent_eval_telemetry,
                    "attach_transcript_telemetry",
                    return_value=1,
                    autospec=True,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(
                    eval_mod.main(
                        [
                            "attach-telemetry",
                            "--predictions",
                            str(preds_p),
                            "--grader-case",
                            f"b1={tp}",
                        ]
                    ),
                    0,
                )
            # Cover list-suites text format + prompts/scoring/validation edge branches.
            with (
                mock.patch.object(
                    eval_mod, "discover_suites", return_value=[preds_p], autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as lbuf,
            ):
                self.assertEqual(eval_mod.main(["list-suites"]), 0)
            self.assertIn(str(preds_p), lbuf.getvalue())

            bp_empty = agent_eval_prompts.build_behavior_prompt(
                {
                    "eval_mode": "blind_pressure",
                    "prompt": "do it",
                    "context_preamble": "",
                },
                catalog_md="",
                always_on_md="",
            )
            self.assertIn("do it", bp_empty)
            trig_only = agent_eval_prompts.build_prompt_bundle(
                [], {"rules": [], "skills": []}, "", mode="triggers"
            )
            self.assertEqual(trig_only["behavior_prompts"], [])
            beh_non_dict = agent_eval_scoring._score_behavior_case(
                {"id": "b2", "rubric": ["c1"]},
                {"response": "ok", "commands": [], "rubric_results": ["not-dict"]},
            )
            self.assertFalse(beh_non_dict["passed"])
            # Always-on rules README.md skipped; blind_pressure empty target; trigger overlaps.
            ao_dir = root / "ao_rules"
            ao_dir.mkdir()
            (ao_dir / "README.md").write_text("# readme\n", encoding="utf-8")
            (ao_dir / "non_ao.md").write_text(
                "---\ntrigger: model_decision\ndescription: x\n---\nbody\n",
                encoding="utf-8",
            )
            self.assertEqual(
                agent_eval_validation.load_always_on_rules_markdown(rules_dir=ao_dir),
                "",
            )
            self.assertEqual(
                agent_eval_validation._check_blind_pressure_leakage(
                    "c1", "", "plain text"
                ),
                [],
            )
            self.assertEqual(
                agent_eval_validation.load_live_catalog(
                    rules_dir=ao_dir, skills_dir=root / "no_skills"
                )["skills"],
                [],
            )
            s_dir = root / "skills_val"
            (s_dir / "sk_a" / "evals").mkdir(parents=True)
            (s_dir / "sk_a" / "SKILL.md").write_text(
                "---\nname: sk_a\ndescription: d\n---\n", encoding="utf-8"
            )
            (s_dir / "sk_a" / "evals" / "suite.json").write_text("{}", encoding="utf-8")
            (ao_dir / "rule_a.md").write_text(
                "---\ntrigger: model_decision\ndescription: d\n---\n", encoding="utf-8"
            )
            re_dir = root / "re_val"
            re_dir.mkdir()
            (re_dir / "rule_a.json").write_text("{}", encoding="utf-8")
            ov_suite = re_dir / "rule_a.json"
            ov_suite.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "rule_a.md",
                        "owner_type": "rule",
                        "trigger_cases": [
                            {
                                "id": "ov1",
                                "prompt": "p",
                                "expected_rules": ["rule_a.md"],
                                "forbidden_rules": ["rule_a.md"],
                                "expected_skills": ["sk_a"],
                                "forbidden_skills": ["sk_a"],
                            }
                        ],
                        "behavior_cases": [],
                    }
                ),
                encoding="utf-8",
            )
            ov_errs = agent_eval_validation.validate_local_suites(
                [ov_suite],
                rules_dir=ao_dir,
                skills_dir=s_dir,
                rule_evals_dir=re_dir,
                check_all_coverage=True,
            )
            self.assertTrue(
                any("expected_rules and forbidden_rules overlap" in e for e in ov_errs)
            )
            self.assertTrue(
                any(
                    "expected_skills and forbidden_skills overlap" in e for e in ov_errs
                )
            )
            bad_owner_sk = s_dir / "sk_a" / "evals" / "suite.json"
            bad_owner_sk.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "sk_wrong",
                        "owner_type": "skill",
                        "trigger_cases": [{"id": "skt1", "prompt": "p"}],
                        "behavior_cases": [],
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(
                any(
                    "unknown owner skill" in e
                    for e in agent_eval_validation.validate_local_suites(
                        [bad_owner_sk],
                        rules_dir=ao_dir,
                        skills_dir=s_dir,
                        rule_evals_dir=re_dir,
                    )
                )
            )
            # Skill owner matching known skill but wrong parent dir name hits validation line 306.
            wrong_dir_sk = s_dir / "other_dir" / "evals" / "suite.json"
            wrong_dir_sk.parent.mkdir(parents=True)
            wrong_dir_sk.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "sk_a",
                        "owner_type": "skill",
                        "trigger_cases": [
                            {"id": "wd1", "prompt": "p", "expected_skills": ["sk_a"]}
                        ],
                        "behavior_cases": [],
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(
                any(
                    "does not match skill directory" in e
                    for e in agent_eval_validation.validate_local_suites(
                        [wrong_dir_sk],
                        rules_dir=ao_dir,
                        skills_dir=s_dir,
                        rule_evals_dir=re_dir,
                    )
                )
            )
            no_d = root / "does_not_exist"
            self.assertEqual(
                agent_eval_validation.load_live_catalog(
                    rules_dir=no_d, skills_dir=no_d
                ),
                {"rules": [], "skills": []},
            )
            self.assertEqual(
                agent_eval_validation.load_always_on_rules_markdown(rules_dir=no_d),
                "",
            )
            non_list_sk = re_dir / "rule_a.json"
            non_list_sk.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "rule_a.md",
                        "owner_type": "rule",
                        "trigger_cases": [
                            {
                                "id": "nl1",
                                "prompt": "p",
                                "expected_rules": ["rule_a.md"],
                                "expected_skills": "not-a-list",
                            }
                        ],
                        "behavior_cases": [],
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(
                agent_eval_validation.validate_local_suites(
                    [non_list_sk],
                    rules_dir=ao_dir,
                    skills_dir=s_dir,
                    rule_evals_dir=re_dir,
                )
            )


if __name__ == "__main__":
    unittest.main()
