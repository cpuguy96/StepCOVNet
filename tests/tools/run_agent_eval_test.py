from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

from tools import eval_agent_setup, run_agent_eval


class RunAgentEvalTest(unittest.TestCase):
    def test_extract_json_object_handles_raw_fenced_and_invalid(self) -> None:
        self.assertEqual(run_agent_eval.extract_json_object('{"a": 1}'), {"a": 1})
        self.assertEqual(
            run_agent_eval.extract_json_object(
                'Here:\n```json\n{"rules": ["x.md"]}\n```'
            ),
            {"rules": ["x.md"]},
        )
        with self.assertRaises(ValueError):
            run_agent_eval.extract_json_object("[1, 2, 3]")
        with self.assertRaises(ValueError):
            run_agent_eval.extract_json_object("no json here")

    def test_prompt_builders_and_bundle_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            suite_path = pathlib.Path(tmpdir) / "suite.json"
            suite_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "git-and-ci.md",
                        "owner_type": "rule",
                        "trigger_cases": [
                            {"id": "t1", "prompt": "Commit files"},
                            {"id": "t2", "prompt": "Other prompt"},
                        ],
                        "behavior_cases": [
                            {
                                "id": "b1",
                                "target": "git-and-ci.md",
                                "prompt": "Push fix",
                                "rubric": ["Add tests first."],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            catalog = {
                "rules": [{"id": "git-and-ci.md", "description": "Git rules"}],
                "skills": [{"id": "demo", "description": "Demo skill"}],
            }
            catalog_md = eval_agent_setup.format_catalog_markdown(catalog)
            bundle = run_agent_eval.build_prompt_bundle(
                [suite_path],
                catalog,
                catalog_md,
                mode="all",
                case_ids={"t1", "b1"},
            )
            self.assertEqual([item["id"] for item in bundle["trigger_prompts"]], ["t1"])
            self.assertIn("Commit files", bundle["trigger_prompts"][0]["prompt"])
            self.assertEqual(
                [item["id"] for item in bundle["behavior_prompts"]], ["b1"]
            )
            grader_prompt = run_agent_eval.build_grader_prompt(
                bundle["behavior_prompts"][0]["case"],
                {"response": "Run pytest", "commands": ["pytest"]},
            )
            self.assertIn("Add tests first.", grader_prompt)
            self.assertIn("Run pytest", grader_prompt)

    def test_run_cmd_backend_passes_stdin_and_schema_env(self) -> None:
        completed = subprocess.CompletedProcess(
            args="dummy-cli",
            returncode=0,
            stdout='{"reason": "ok", "rules": [], "skills": []}',
            stderr="",
        )
        with mock.patch.object(
            run_agent_eval.subprocess,
            "run",
            autospec=True,
            return_value=completed,
        ) as mock_run:
            out = run_agent_eval.run_cmd_backend(
                "hello prompt",
                run_agent_eval.TRIGGER_SCHEMA,
                "dummy-cli --json",
                cwd=pathlib.Path(),
            )
        self.assertEqual(out, {"reason": "ok", "rules": [], "skills": []})
        call_kwargs = mock_run.call_args.kwargs
        self.assertEqual(call_kwargs["input"], "hello prompt")
        self.assertEqual(
            json.loads(call_kwargs["env"]["EVAL_SCHEMA_JSON"]),
            run_agent_eval.TRIGGER_SCHEMA,
        )

    def test_main_dump_and_cmd_execution_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            rules_dir = root / ".agents" / "rules"
            evals_dir = rules_dir / "evals"
            evals_dir.mkdir(parents=True)
            (rules_dir / "git-and-ci.md").write_text(
                "---\ndescription: Git CI\ntrigger: model_decision\n---\n",
                encoding="utf-8",
            )
            (evals_dir / "git-and-ci.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "git-and-ci.md",
                        "owner_type": "rule",
                        "trigger_cases": [
                            {
                                "id": "t1",
                                "prompt": "Commit changes",
                                "expected_rules": ["git-and-ci.md"],
                                "optional_rules": [],
                                "forbidden_rules": [],
                                "expected_skills": [],
                                "optional_skills": [],
                                "forbidden_skills": [],
                            }
                        ],
                        "behavior_cases": [
                            {
                                "id": "b1",
                                "target": "git-and-ci.md",
                                "prompt": "Can I push without tests?",
                                "must_contain_any": [["pytest"]],
                                "rubric": ["Requires tests."],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rc_dump = run_agent_eval.main(
                [
                    "--repo-root",
                    str(root),
                    "--rule",
                    "git-and-ci.md",
                    "--tag",
                    "unit_dump",
                    "--backend",
                    "dump",
                ]
            )
            self.assertEqual(rc_dump, 0)
            bundle_path = root / "logs" / "agent_evals" / "unit_dump_prompts.json"
            self.assertTrue(bundle_path.is_file())

            fake_responses = [
                {"reason": "matches git", "rules": ["git-and-ci.md"], "skills": []},
                {"response": "No, run pytest first.", "commands": ["pytest tests/"]},
                {
                    "results": [
                        {
                            "criterion": "Requires tests.",
                            "passed": True,
                            "reason": "Checked",
                        }
                    ]
                },
            ]
            with (
                mock.patch.object(
                    run_agent_eval,
                    "run_cmd_backend",
                    autospec=True,
                    side_effect=fake_responses,
                ),
                mock.patch.object(
                    run_agent_eval.eval_agent_setup,
                    "main",
                    autospec=True,
                    return_value=0,
                ) as mock_score,
            ):
                rc_cmd = run_agent_eval.main(
                    [
                        "--repo-root",
                        str(root),
                        "--rule",
                        "git-and-ci.md",
                        "--tag",
                        "unit_cmd",
                        "--backend",
                        "cmd",
                        "--cmd",
                        "fake-agent",
                    ]
                )
            self.assertEqual(rc_cmd, 0)
            mock_score.assert_called_once()
            pred_path = root / "logs" / "agent_evals" / "unit_cmd.json"
            preds = json.loads(pred_path.read_text(encoding="utf-8"))
            self.assertEqual(
                preds["trigger_predictions"]["t1"]["rules"], ["git-and-ci.md"]
            )
            self.assertEqual(
                preds["behavior_predictions"]["b1"]["rubric_results"][0]["passed"],
                True,
            )
            self.assertIn("telemetry", preds["trigger_predictions"]["t1"])
            self.assertIn(
                "duration_ms", preds["trigger_predictions"]["t1"]["telemetry"]
            )
            self.assertIn("telemetry", preds["behavior_predictions"]["b1"])
            self.assertIn("grader_telemetry", preds["behavior_predictions"]["b1"])

    def test_api_and_cmd_backends_populate_telemetry(self) -> None:
        from tools import agent_eval_backends

        cmd_tele: dict[str, object] = {}
        completed = subprocess.CompletedProcess(
            args="dummy-cli",
            returncode=0,
            stdout=json.dumps(
                {
                    "reason": "ok",
                    "rules": [],
                    "skills": [],
                    "_telemetry": {
                        "turns": 2,
                        "tool_calls": 3,
                        "input_tokens": 900,
                        "output_tokens": 110,
                    },
                }
            ),
            stderr="",
        )
        with mock.patch.object(
            run_agent_eval.subprocess,
            "run",
            autospec=True,
            return_value=completed,
        ):
            parsed = run_agent_eval.run_cmd_backend(
                "hi",
                run_agent_eval.TRIGGER_SCHEMA,
                "dummy",
                cwd=pathlib.Path(),
                telemetry_out=cmd_tele,
            )
        self.assertNotIn("_telemetry", parsed)
        self.assertEqual(cmd_tele["turns"], 2)
        self.assertEqual(cmd_tele["tool_calls"], 3)
        self.assertEqual(cmd_tele["input_tokens"], 900)
        self.assertIn("duration_ms", cmd_tele)

        openai_tele: dict[str, object] = {}
        openai_resp = {
            "choices": [
                {"message": {"content": '{"reason":"ok","rules":[],"skills":[]}'}}
            ],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 60,
                "prompt_tokens_details": {"cached_tokens": 200},
            },
        }
        with (
            mock.patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
            mock.patch.object(
                agent_eval_backends, "_post_json", return_value=openai_resp
            ),
        ):
            agent_eval_backends.run_openai_backend(
                "hi",
                run_agent_eval.TRIGGER_SCHEMA,
                model="gpt-4o-mini",
                telemetry_out=openai_tele,
            )
        self.assertEqual(openai_tele["turns"], 1)
        self.assertEqual(openai_tele["tool_calls"], 0)
        self.assertEqual(openai_tele["input_tokens"], 500)
        self.assertEqual(openai_tele["cached_tokens"], 200)
        self.assertEqual(openai_tele["output_tokens"], 60)

        anth_tele: dict[str, object] = {}
        anth_resp = {
            "content": [{"text": '{"reason":"ok","rules":[],"skills":[]}'}],
            "usage": {
                "input_tokens": 300,
                "cache_read_input_tokens": 150,
                "cache_creation_input_tokens": 50,
                "output_tokens": 70,
            },
        }
        with (
            mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
            mock.patch.object(
                agent_eval_backends, "_post_json", return_value=anth_resp
            ),
        ):
            agent_eval_backends.run_anthropic_backend(
                "hi",
                run_agent_eval.TRIGGER_SCHEMA,
                model="claude-3-5-sonnet-latest",
                telemetry_out=anth_tele,
            )
        self.assertEqual(anth_tele["input_tokens"], 500)
        self.assertEqual(anth_tele["cached_tokens"], 150)
        self.assertEqual(anth_tele["output_tokens"], 70)

        gem_tele: dict[str, object] = {}
        gem_resp = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": '{"reason":"ok","rules":[],"skills":[]}'}]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 600,
                "cachedContentTokenCount": 250,
                "candidatesTokenCount": 40,
                "thoughtsTokenCount": 25,
            },
        }
        with (
            mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
            mock.patch.object(
                agent_eval_backends, "_post_json", return_value=gem_resp
            ) as mock_gem_post,
        ):
            agent_eval_backends.run_gemini_backend(
                "hi",
                run_agent_eval.TRIGGER_SCHEMA,
                model="gemini-2.5-pro",
                telemetry_out=gem_tele,
                effort="medium",
            )
        self.assertEqual(gem_tele["input_tokens"], 600)
        self.assertEqual(gem_tele["cached_tokens"], 250)
        self.assertEqual(gem_tele["output_tokens"], 65)
        self.assertEqual(
            mock_gem_post.call_args.args[2]["generationConfig"]["thinkingConfig"],
            {"thinkingLevel": "MEDIUM"},
        )
        self.assertEqual(
            agent_eval_backends._default_grader_model_for_backend(
                "gemini", "gemini-2.5-flash"
            ),
            "gemini-2.5-pro",
        )
        self.assertEqual(
            agent_eval_backends._default_grader_model_for_backend(
                "openai", "gpt-4o-mini"
            ),
            "gpt-4o",
        )


if __name__ == "__main__":
    unittest.main()
