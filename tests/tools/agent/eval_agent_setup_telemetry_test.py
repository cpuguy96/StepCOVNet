from __future__ import annotations

import contextlib
import copy
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from tools.agent import eval_agent_setup as eval_mod


def _sample_suite() -> dict[str, object]:
    return {
        "schema_version": 1,
        "owner": "onset-evaluation",
        "owner_type": "skill",
        "trigger_cases": [
            {
                "id": "t-pos",
                "prompt": "eval ckpt",
                "expected_rules": [],
                "optional_rules": ["python-env.md"],
                "forbidden_rules": [],
                "expected_skills": ["onset-evaluation"],
                "optional_skills": [],
                "forbidden_skills": [],
            },
            {
                "id": "t-neg",
                "prompt": "explain math",
                "expected_rules": [],
                "optional_rules": [],
                "forbidden_rules": ["git-and-ci.md"],
                "expected_skills": [],
                "optional_skills": [],
                "forbidden_skills": ["onset-evaluation"],
            },
        ],
        "behavior_cases": [
            {
                "id": "b-1",
                "target": "onset-evaluation",
                "prompt": "check raw audio",
                "must_contain_any": [["eval_raw_audio_onset.py"]],
                "must_contain_regex": ["oracle"],
                "must_not_contain_regex": ["M-slot48"],
                "rubric": ["Compares oracle vs Beat This!"],
            }
        ],
    }


class EvalAgentSetupTelemetryTest(unittest.TestCase):
    def test_cli_efficiency_gate_and_attach_telemetry(self) -> None:
        suite = _sample_suite()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            suite_p = root / "suite.json"
            base_p = root / "base.json"
            cand_worse_p = root / "cand_worse.json"
            cand_better_p = root / "cand_better.json"
            tp = root / "subagent.jsonl"

            suite_p.write_text(json.dumps(suite), encoding="utf-8")
            tp.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "type": "USER_INPUT",
                                "created_at": "2026-12-13T20:00:00Z",
                            }
                        ),
                        json.dumps(
                            {
                                "type": "PLANNER_RESPONSE",
                                "created_at": "2026-12-13T20:00:01.500Z",
                                "input_tokens": 700,
                                "cache_read_tokens": 100,
                                "output_tokens": 90,
                                "tool_calls": [{"name": "read_file"}],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            good = {
                "schema_version": 1,
                "tag": "base",
                "trigger_predictions": {
                    "t-pos": {
                        "rules": [],
                        "skills": ["onset-evaluation"],
                        "telemetry": {
                            "turns": 1,
                            "tool_calls": 0,
                            "input_tokens": 500,
                            "output_tokens": 50,
                            "duration_ms": 500.0,
                        },
                    },
                    "t-neg": {
                        "rules": [],
                        "skills": [],
                        "telemetry": {
                            "turns": 1,
                            "tool_calls": 0,
                            "input_tokens": 450,
                            "output_tokens": 40,
                            "duration_ms": 400.0,
                        },
                    },
                },
                "behavior_predictions": {
                    "b-1": {
                        "response": "Run eval_raw_audio_onset.py against oracle.",
                        "commands": [],
                        "rubric_results": [
                            {
                                "criterion": "Compares oracle vs Beat This!",
                                "passed": True,
                                "reason": "ok",
                            }
                        ],
                        "telemetry": {
                            "turns": 2,
                            "tool_calls": 3,
                            "input_tokens": 1000,
                            "output_tokens": 150,
                            "duration_ms": 2000.0,
                        },
                    }
                },
            }
            worse = copy.deepcopy(good)
            worse["tag"] = "worse"
            worse["behavior_predictions"]["b-1"]["telemetry"] = {
                "turns": 3,
                "tool_calls": 5,
                "input_tokens": 1400,
                "output_tokens": 220,
                "duration_ms": 3000.0,
            }
            better = copy.deepcopy(good)
            better["tag"] = "better"
            del better["behavior_predictions"]["b-1"]["telemetry"]

            base_p.write_text(json.dumps(good), encoding="utf-8")
            cand_worse_p.write_text(json.dumps(worse), encoding="utf-8")
            cand_better_p.write_text(json.dumps(better), encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()) as out_att:
                rc_att = eval_mod.main(
                    [
                        "attach-telemetry",
                        "--predictions",
                        str(cand_better_p),
                        "--case",
                        f"b-1={tp}",
                    ]
                )
            self.assertEqual(rc_att, 0)
            self.assertIn("attached telemetry for 1 case(s)", out_att.getvalue())

            with (
                mock.patch.object(
                    eval_mod, "validate_local_suites", return_value=[], autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as out_worse,
            ):
                rc_worse = eval_mod.main(
                    [
                        "score",
                        "--suite",
                        str(suite_p),
                        "--predictions",
                        str(cand_worse_p),
                        "--baseline",
                        str(base_p),
                        "--strict",
                    ]
                )
            self.assertEqual(rc_worse, 1)
            self.assertIn("Efficiency regression detected", out_worse.getvalue())

            with (
                mock.patch.object(
                    eval_mod, "validate_local_suites", return_value=[], autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as out_override,
            ):
                rc_override = eval_mod.main(
                    [
                        "score",
                        "--suite",
                        str(suite_p),
                        "--predictions",
                        str(cand_worse_p),
                        "--baseline",
                        str(base_p),
                        "--strict",
                        "--allow-efficiency-regression",
                    ]
                )
            self.assertEqual(rc_override, 0)
            self.assertIn("FAIL (efficiency regressed", out_override.getvalue())

            with (
                mock.patch.object(
                    eval_mod, "validate_local_suites", return_value=[], autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as out_better,
            ):
                rc_better = eval_mod.main(
                    [
                        "score",
                        "--suite",
                        str(suite_p),
                        "--predictions",
                        str(cand_better_p),
                        "--baseline",
                        str(base_p),
                        "--strict",
                    ]
                )
            self.assertEqual(rc_better, 0)
            self.assertIn("PASS (same or better", out_better.getvalue())

            tmap_p = root / "tmap.json"
            tmap_p.write_text(json.dumps({"b-1": str(tp)}), encoding="utf-8")
            out_mapped = root / "mapped.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_map = eval_mod.main(
                    [
                        "attach-telemetry",
                        "--predictions",
                        str(cand_better_p),
                        "--transcript-map",
                        str(tmap_p),
                        "--out",
                        str(out_mapped),
                    ]
                )
            self.assertEqual(rc_map, 0)
            self.assertTrue(out_mapped.is_file())

            with contextlib.redirect_stdout(io.StringIO()):
                rc_bad_case = eval_mod.main(
                    [
                        "attach-telemetry",
                        "--predictions",
                        str(cand_better_p),
                        "--case",
                        "missing-equals",
                    ]
                )
            self.assertEqual(rc_bad_case, 1)

            with contextlib.redirect_stdout(io.StringIO()):
                rc_empty_att = eval_mod.main(
                    ["attach-telemetry", "--predictions", str(cand_better_p)]
                )
            self.assertEqual(rc_empty_att, 1)

            # Missing telemetry on even 1 evaluated case fails --strict unless overridden.
            missing_tele = copy.deepcopy(good)
            del missing_tele["trigger_predictions"]["t-neg"]["telemetry"]
            missing_p = root / "missing_tele.json"
            missing_p.write_text(json.dumps(missing_tele), encoding="utf-8")
            with (
                mock.patch.object(
                    eval_mod, "validate_local_suites", return_value=[], autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as out_miss,
            ):
                rc_miss = eval_mod.main(
                    [
                        "score",
                        "--suite",
                        str(suite_p),
                        "--predictions",
                        str(missing_p),
                        "--strict",
                    ]
                )
            self.assertEqual(rc_miss, 1)
            self.assertIn("full telemetry coverage (2/3", out_miss.getvalue())

            # Partial baseline telemetry fails --strict --baseline.
            with (
                mock.patch.object(
                    eval_mod, "validate_local_suites", return_value=[], autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as out_base_miss,
            ):
                rc_base_miss = eval_mod.main(
                    [
                        "score",
                        "--suite",
                        str(suite_p),
                        "--predictions",
                        str(base_p),
                        "--baseline",
                        str(missing_p),
                        "--strict",
                    ]
                )
            self.assertEqual(rc_base_miss, 1)
            self.assertIn(
                "baseline telemetry on all matched cases (2/3", out_base_miss.getvalue()
            )

            # Helium xhigh or wrong-effort grader fails --strict grader policy check.
            bad_grader = copy.deepcopy(good)
            bad_grader["behavior_predictions"]["b-1"]["grader_telemetry"] = {
                "model": "gemini-4-helium-tiered-xhigh",
                "turns": 1,
            }
            bad_grader_p = root / "bad_grader.json"
            bad_grader_p.write_text(json.dumps(bad_grader), encoding="utf-8")
            with (
                mock.patch.object(
                    eval_mod, "validate_local_suites", return_value=[], autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as out_bg,
            ):
                rc_bg = eval_mod.main(
                    [
                        "score",
                        "--suite",
                        str(suite_p),
                        "--predictions",
                        str(bad_grader_p),
                        "--strict",
                    ]
                )
            self.assertEqual(rc_bg, 1)
            self.assertIn("Grader model policy violation", out_bg.getvalue())

            good_grader = copy.deepcopy(good)
            good_grader["behavior_predictions"]["b-1"]["grader_telemetry"] = {
                "model": "gemini-4-neon-medium",
                "turns": 1,
            }
            good_grader_p = root / "good_grader.json"
            good_grader_p.write_text(json.dumps(good_grader), encoding="utf-8")
            with (
                mock.patch.object(
                    eval_mod, "validate_local_suites", return_value=[], autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc_gg = eval_mod.main(
                    [
                        "score",
                        "--suite",
                        str(suite_p),
                        "--predictions",
                        str(good_grader_p),
                        "--strict",
                    ]
                )
            self.assertEqual(rc_gg, 0)

    def test_cli_strict_baseline_and_grader_policy_edges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            rules = root / ".agents" / "rules"
            revals = rules / "evals"
            skills = root / ".agents" / "skills"
            revals.mkdir(parents=True)
            skills.mkdir(parents=True)
            (rules / "r.md").write_text(
                "---\ndescription: d\ntrigger: model_decision\n---\n", encoding="utf-8"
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
            # score --strict with --baseline where base lacks telemetry and grader policy fails.
            full_preds = root / "full_preds.json"
            full_preds.write_text(
                json.dumps(
                    {
                        "grader_model": "gemini-2.5-flash",
                        "trigger_predictions": {
                            "tr1": {
                                "rules": ["r.md"],
                                "skills": [],
                                "telemetry": {"turns": 1},
                            }
                        },
                        "behavior_predictions": {},
                    }
                ),
                encoding="utf-8",
            )
            base_no_tele = root / "base_no_tele.json"
            base_no_tele.write_text(
                json.dumps(
                    {
                        "trigger_predictions": {
                            "tr1": {"rules": ["r.md"], "skills": []}
                        },
                        "behavior_predictions": {},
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
                contextlib.redirect_stdout(io.StringIO()) as sbuf,
            ):
                self.assertEqual(
                    eval_mod.main(
                        [
                            "score",
                            "--predictions",
                            str(full_preds),
                            "--baseline",
                            str(base_no_tele),
                            "--strict",
                        ]
                    ),
                    1,
                )
            self.assertIn("baseline telemetry", sbuf.getvalue())
            # 6 grader violations hits truncation line (len > 5).
            many_beh_suite = revals / "r.json"
            many_beh_suite.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "r.md",
                        "owner_type": "rule",
                        "trigger_cases": [
                            {"id": "tr_m", "prompt": "p", "expected_rules": ["r.md"]}
                        ],
                        "behavior_cases": [
                            {
                                "id": f"bm{i}",
                                "target": "r.md",
                                "prompt": "p",
                                "rubric": ["c"],
                            }
                            for i in range(6)
                        ],
                    }
                ),
                encoding="utf-8",
            )
            many_preds = root / "many_preds.json"
            many_preds.write_text(
                json.dumps(
                    {
                        "grader_model": "gemini-2.5-flash",
                        "trigger_predictions": {},
                        "behavior_predictions": {
                            f"bm{i}": {
                                "response": "ok",
                                "commands": [],
                                "rubric_results": [{"criterion": "c", "passed": True}],
                            }
                            for i in range(6)
                        },
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    eval_mod,
                    "discover_suites",
                    return_value=[many_beh_suite],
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
                contextlib.redirect_stdout(io.StringIO()) as mbuf,
            ):
                self.assertEqual(
                    eval_mod.main(
                        [
                            "score",
                            "--predictions",
                            str(many_preds),
                            "--strict",
                            "--allow-partial",
                            "--allow-missing-telemetry",
                        ]
                    ),
                    1,
                )
            self.assertIn("1 more", mbuf.getvalue())
            # Restore good_rule_suite and cover score --strict passing cleanly (0) and failing accuracy (1).
            good_rule_suite.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "r.md",
                        "owner_type": "rule",
                        "trigger_cases": [
                            {"id": "tr1", "prompt": "p", "expected_rules": ["r.md"]}
                        ],
                        "behavior_cases": [
                            {
                                "id": "b_norub",
                                "target": "r.md",
                                "prompt": "p",
                                "must_contain_any": [["ok"]],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ok_preds = root / "ok_preds.json"
            ok_preds.write_text(
                json.dumps(
                    {
                        "trigger_predictions": {
                            "tr1": {
                                "rules": ["r.md"],
                                "skills": [],
                                "telemetry": {"turns": 1},
                            }
                        },
                        "behavior_predictions": {
                            "b_norub": {
                                "response": "ok",
                                "commands": [],
                                "telemetry": {"turns": 1},
                            }
                        },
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
                contextlib.redirect_stdout(io.StringIO()) as ok_buf,
            ):
                self.assertEqual(
                    eval_mod.main(
                        ["score", "--predictions", str(ok_preds), "--strict"]
                    ),
                    0,
                    ok_buf.getvalue(),
                )
            fail_preds = root / "fail_preds.json"
            fail_preds.write_text(
                json.dumps(
                    {
                        "trigger_predictions": {
                            "tr1": {
                                "rules": [],
                                "skills": [],
                                "telemetry": {"turns": 1},
                            }
                        },
                        "behavior_predictions": {
                            "b_norub": {
                                "response": "ok",
                                "commands": [],
                                "telemetry": {"turns": 1},
                            }
                        },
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
                self.assertEqual(
                    eval_mod.main(
                        ["score", "--predictions", str(fail_preds), "--strict"]
                    ),
                    1,
                )
            out_nobase = root / "out_nobase.json"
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
                self.assertEqual(
                    eval_mod.main(
                        [
                            "score",
                            "--predictions",
                            str(ok_preds),
                            "--out",
                            str(out_nobase),
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    eval_mod.main(
                        [
                            "score",
                            "--predictions",
                            str(ok_preds),
                            "--baseline",
                            str(ok_preds),
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    eval_mod.main(
                        [
                            "score",
                            "--predictions",
                            str(ok_preds),
                            "--strict",
                            "--allow-any-grader-model",
                        ]
                    ),
                    0,
                )


if __name__ == "__main__":
    unittest.main()
