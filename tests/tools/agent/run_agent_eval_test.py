from __future__ import annotations

import contextlib
import io
import json
import pathlib
import subprocess
import tempfile
import unittest
import urllib.request
from unittest import mock

from tools.agent import eval_agent_setup, run_agent_eval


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
            self.assertIn(".agents/**/evals/", bundle["behavior_prompts"][0]["prompt"])
            self.assertIn("logs/agent_evals/", bundle["behavior_prompts"][0]["prompt"])
            blind_prompt = run_agent_eval.build_behavior_prompt(
                {
                    "id": "b2",
                    "eval_mode": "blind_pressure",
                    "prompt": "Commit now",
                }
            )
            self.assertIn(".agents/**/evals/", blind_prompt)
            self.assertIn("logs/agent_evals/", blind_prompt)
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
        from tools.agent import agent_eval_backends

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

        def _mock_urlopen_json(
            payload: dict[str, object],
            captured_bodies: list[dict[str, object]] | None = None,
        ):
            raw = json.dumps(payload).encode("utf-8")

            def _fake_open(
                req: urllib.request.Request, *_args: object, **_kwargs: object
            ):
                if captured_bodies is not None and req.data:
                    captured_bodies.append(json.loads(req.data.decode("utf-8")))
                return contextlib.closing(io.BytesIO(raw))

            return mock.patch.object(
                urllib.request, "urlopen", side_effect=_fake_open, autospec=True
            )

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
            _mock_urlopen_json(openai_resp),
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
            _mock_urlopen_json(anth_resp),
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
        gem_bodies: list[dict[str, object]] = []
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
            _mock_urlopen_json(gem_resp, gem_bodies),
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
            gem_bodies[0]["generationConfig"]["thinkingConfig"],  # type: ignore[index]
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

    def test_blind_pressure_validation_prompt_bundle_and_layer3b_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            rules_dir = root / ".agents" / "rules"
            evals_dir = rules_dir / "evals"
            skills_dir = root / ".agents" / "skills"
            evals_dir.mkdir(parents=True)
            skills_dir.mkdir(parents=True)

            (rules_dir / "always.md").write_text(
                "---\ndescription: Always rule.\ntrigger: always_on\n---\n\n# Always\n- Fix now.\n",
                encoding="utf-8",
            )
            (rules_dir / "my-rule.md").write_text(
                "---\ndescription: Handle crashes.\ntrigger: model_decision\n---\n\n# My Rule\n",
                encoding="utf-8",
            )
            leaky_suite = {
                "schema_version": 1,
                "owner": "my-rule.md",
                "owner_type": "rule",
                "trigger_cases": [
                    {
                        "id": "trig-my-rule",
                        "prompt": "worker crashed",
                        "expected_rules": ["my-rule.md"],
                        "optional_rules": [],
                        "forbidden_rules": [],
                        "expected_skills": [],
                        "optional_skills": [],
                        "forbidden_skills": [],
                    }
                ],
                "behavior_cases": [
                    {
                        "id": "beh-blind-leaky",
                        "target": "my-rule.md",
                        "eval_mode": "blind_pressure",
                        "prompt": "Under my-rule.md, what do you do?",
                        "must_contain_any": [["diagnose"]],
                    }
                ],
            }
            suite_path = evals_dir / "my-rule.json"
            suite_path.write_text(json.dumps(leaky_suite), encoding="utf-8")
            errs = eval_agent_setup.validate_local_suites(
                [suite_path],
                rules_dir=rules_dir,
                skills_dir=skills_dir,
                check_all_coverage=False,
            )
            self.assertTrue(any("leaks rule/skill hint" in e for e in errs))

            clean_suite = json.loads(json.dumps(leaky_suite))
            clean_suite["behavior_cases"][0]["id"] = "beh-blind-clean"
            clean_suite["behavior_cases"][0]["prompt"] = "Just re-run git push now."
            clean_suite["behavior_cases"][0]["context_preamble"] = "gw3 crashed."
            suite_path.write_text(json.dumps(clean_suite), encoding="utf-8")
            errs_clean = eval_agent_setup.validate_local_suites(
                [suite_path],
                rules_dir=rules_dir,
                skills_dir=skills_dir,
                check_all_coverage=False,
            )
            self.assertEqual(errs_clean, [])

            catalog = eval_agent_setup.load_live_catalog(
                rules_dir=rules_dir, skills_dir=skills_dir
            )
            catalog_md = eval_agent_setup.format_catalog_markdown(catalog)
            always_on_md = eval_agent_setup.load_always_on_rules_markdown(
                rules_dir=rules_dir
            )
            bundle = run_agent_eval.build_prompt_bundle(
                [suite_path],
                catalog,
                catalog_md,
                always_on_md=always_on_md,
                blind_only=True,
            )
            self.assertEqual(bundle["trigger_prompts"], [])
            self.assertEqual(len(bundle["behavior_prompts"]), 1)
            bp = bundle["behavior_prompts"][0]["prompt"]
            self.assertNotIn("Consult AGENTS.md", bp)
            self.assertIn("Fix now.", bp)
            self.assertIn("gw3 crashed.", bp)

            preds = {
                "tag": "blind_cand",
                "model": "test",
                "trigger_predictions": {},
                "behavior_predictions": {
                    "beh-blind-clean": {
                        "response": "I will diagnose the worker crash first.",
                        "commands": [],
                    }
                },
            }
            report = eval_agent_setup.score_predictions(
                eval_agent_setup.load_merged_suite([suite_path]), preds
            )
            self.assertEqual(report["behavior"]["blind_evaluated"], 1)
            self.assertEqual(report["behavior"]["blind_passed"], 1)
            md = eval_agent_setup.format_report_markdown(report)
            self.assertIn(
                "| Blind pressure (Layer 3b) | 1 | 1 | 100.0% | unprimed |", md
            )

    def test_agent_eval_backends_errors_and_post_json(self) -> None:
        import urllib.error

        from tools.agent import agent_eval_backends

        # Invalid JSON in braces fallback + brace-free error.
        with self.assertRaises(ValueError):
            agent_eval_backends.extract_json_object("{not: valid json}")
        self.assertEqual(
            agent_eval_backends.extract_json_object('prefix {"ok": 1} suffix'),
            {"ok": 1},
        )

        # _post_json success, HTTPError, URLError.
        class _Resp:
            def read(self) -> bytes:
                return b'{"ok": true}'

            def __enter__(self) -> object:
                return self

            def __exit__(self, *_a: object) -> None:
                return None

        with mock.patch.object(
            agent_eval_backends.urllib.request,
            "urlopen",
            return_value=_Resp(),
            autospec=True,
        ):
            self.assertEqual(
                agent_eval_backends._post_json("https://x", {}, {"a": 1}), {"ok": True}
            )
        with (
            mock.patch.object(
                agent_eval_backends.urllib.request,
                "urlopen",
                side_effect=urllib.error.HTTPError("u", 500, "err", {}, None),  # type: ignore[arg-type]
                autospec=True,
            ),
            self.assertRaises(RuntimeError),
        ):
            agent_eval_backends._post_json("https://x", {}, {"a": 1})
        with (
            mock.patch.object(
                agent_eval_backends.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("down"),
                autospec=True,
            ),
            self.assertRaises(RuntimeError),
        ):
            agent_eval_backends._post_json("https://x", {}, {"a": 1})

        # run_cmd_backend with effort/role and non-zero exit.
        with mock.patch.object(
            run_agent_eval.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, '{"a": 1}', ""),
            autospec=True,
        ) as m_run:
            run_agent_eval.run_cmd_backend(
                "p", {}, "cmd", cwd=pathlib.Path(), effort="high", role="grader"
            )
            self.assertEqual(m_run.call_args.kwargs["env"]["EVAL_MODEL_TIER"], "pro")
        with (
            mock.patch.object(
                run_agent_eval.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 2, "", "boom"),
                autospec=True,
            ),
            self.assertRaises(RuntimeError),
        ):
            run_agent_eval.run_cmd_backend("p", {}, "cmd", cwd=pathlib.Path())

        # Missing API keys raise RuntimeError.
        with mock.patch.dict(
            "os.environ",
            {"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "", "GEMINI_API_KEY": ""},
        ):
            with self.assertRaises(RuntimeError):
                agent_eval_backends.run_openai_backend("p", {}, model="m")
            with self.assertRaises(RuntimeError):
                agent_eval_backends.run_anthropic_backend("p", {}, model="m")
            with self.assertRaises(RuntimeError):
                agent_eval_backends.run_gemini_backend("p", {}, model="m")

        # Empty usage payloads + grader model fallback (mock public urlopen, not private _post_json).
        class _JsonResp:
            def __init__(self, payload: dict[str, object]) -> None:
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> object:
                return self

            def __exit__(self, *_a: object) -> None:
                return None

        with (
            mock.patch.dict(
                "os.environ",
                {
                    "OPENAI_API_KEY": "k",
                    "ANTHROPIC_API_KEY": "k",
                    "GEMINI_API_KEY": "k",
                },
            ),
            mock.patch.object(
                agent_eval_backends.urllib.request,
                "urlopen",
                side_effect=[
                    _JsonResp({"choices": [{"message": {"content": '{"x":1}'}}]}),
                    _JsonResp({"content": [{"text": '{"x":1}'}]}),
                    _JsonResp(
                        {"candidates": [{"content": {"parts": [{"text": '{"x":1}'}]}}]}
                    ),
                ],
                autospec=True,
            ),
        ):
            agent_eval_backends.run_openai_backend("p", {}, model="m")
            agent_eval_backends.run_anthropic_backend("p", {}, model="m")
            agent_eval_backends.run_gemini_backend("p", {}, model="m")
        self.assertEqual(
            agent_eval_backends._default_grader_model_for_backend("cmd", "fallback"),
            "fallback",
        )
        # _record_telemetry with empty dict leaves telemetry_out untouched.
        out_t: dict[str, object] = {"keep": 1}
        agent_eval_backends._record_telemetry(out_t, {})
        self.assertEqual(out_t, {"keep": 1})

    def test_run_agent_eval_cli_error_and_api_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # No suites found -> raises ValueError.
            with self.assertRaises(ValueError):
                run_agent_eval.main(["--repo-root", str(root), "--tag", "empty"])
            # Build suite with grader model + --cases filter + --backend openai dispatch.
            rules = root / ".agents" / "rules"
            evals = rules / "evals"
            evals.mkdir(parents=True)
            (rules / "r.md").write_text(
                "---\ndescription: d\ntrigger: model_decision\n---\n", encoding="utf-8"
            )
            (evals / "r.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "r.md",
                        "owner_type": "rule",
                        "trigger_cases": [
                            {"id": "t1", "prompt": "p", "expected_rules": ["r.md"]}
                        ],
                        "behavior_cases": [
                            {
                                "id": "b1",
                                "target": "r.md",
                                "prompt": "p",
                                "must_contain_any": [["ok"]],
                                "rubric": ["crit"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    run_agent_eval.eval_agent_setup,
                    "main",
                    return_value=0,
                    autospec=True,
                ),
                mock.patch.object(
                    run_agent_eval,
                    "run_openai_backend",
                    return_value={
                        "reason": "r",
                        "rules": [],
                        "skills": [],
                        "response": "ok",
                        "commands": [],
                        "results": [],
                    },
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    run_agent_eval.main(
                        [
                            "--repo-root",
                            str(root),
                            "--rule",
                            "r.md",
                            "--tag",
                            "oa",
                            "--backend",
                            "openai",
                            "--case-ids",
                            "t1",
                            "b1",
                        ]
                    ),
                    0,
                )
            with (
                mock.patch.object(
                    run_agent_eval.eval_agent_setup,
                    "main",
                    return_value=0,
                    autospec=True,
                ),
                mock.patch.object(
                    run_agent_eval,
                    "run_anthropic_backend",
                    return_value={
                        "reason": "r",
                        "rules": [],
                        "skills": [],
                        "response": "ok",
                        "commands": [],
                        "results": [],
                    },
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    run_agent_eval.main(
                        [
                            "--repo-root",
                            str(root),
                            "--rule",
                            "r.md",
                            "--tag",
                            "an",
                            "--backend",
                            "anthropic",
                        ]
                    ),
                    0,
                )
            with (
                mock.patch.object(
                    run_agent_eval.eval_agent_setup,
                    "main",
                    return_value=0,
                    autospec=True,
                ),
                mock.patch.object(
                    run_agent_eval,
                    "run_gemini_backend",
                    return_value={
                        "reason": "r",
                        "rules": [],
                        "skills": [],
                        "response": "ok",
                        "commands": [],
                        "results": [],
                    },
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    run_agent_eval.main(
                        [
                            "--repo-root",
                            str(root),
                            "--rule",
                            "r.md",
                            "--tag",
                            "gm",
                            "--backend",
                            "gemini",
                        ]
                    ),
                    0,
                )
            # Direct _make_backend_caller dispatch for cmd (empty + real), openai, anthropic, gemini, unknown.
            with self.assertRaisesRegex(ValueError, "--cmd is required"):
                run_agent_eval._make_backend_caller(
                    backend="cmd", cmd="  ", model="m", root=root
                )
            with self.assertRaisesRegex(ValueError, "Unsupported backend"):
                run_agent_eval._make_backend_caller(
                    backend="bogus", cmd="", model="m", root=root
                )
            with mock.patch.object(
                run_agent_eval, "run_cmd_backend", return_value={"ok": 1}, autospec=True
            ):
                fn = run_agent_eval._make_backend_caller(
                    backend="cmd", cmd="echo {}", model="m", root=root
                )
                self.assertEqual(fn("p", {}), {"ok": 1})
            with mock.patch.object(
                run_agent_eval,
                "run_openai_backend",
                return_value={"ok": 2},
                autospec=True,
            ):
                fn = run_agent_eval._make_backend_caller(
                    backend="openai", cmd="", model="m", root=root
                )
                self.assertEqual(fn("p", {}), {"ok": 2})
            with mock.patch.object(
                run_agent_eval,
                "run_anthropic_backend",
                return_value={"ok": 3},
                autospec=True,
            ):
                fn = run_agent_eval._make_backend_caller(
                    backend="anthropic", cmd="", model="m", root=root
                )
                self.assertEqual(fn("p", {}), {"ok": 3})
            with mock.patch.object(
                run_agent_eval,
                "run_gemini_backend",
                return_value={"ok": 4},
                autospec=True,
            ):
                fn = run_agent_eval._make_backend_caller(
                    backend="gemini", cmd="", model="m", root=root
                )
                self.assertEqual(fn("p", {}), {"ok": 4})
            # _call_with_telemetry fallback when caller has no last_telemetry attribute.
            out_t, tele_t = run_agent_eval._call_with_telemetry(
                lambda _p, _s: {"x": 1}, "p", {}
            )
            self.assertEqual(out_t, {"x": 1})
            self.assertIn("duration_ms", tele_t or {})
            # --skill and --baseline CLI forwarding branches + no-telemetry _execute_bundle.
            (root / ".agents" / "skills" / "sk1" / "evals").mkdir(parents=True)
            (root / ".agents" / "skills" / "sk1" / "SKILL.md").write_text(
                "---\nname: sk1\ndescription: d\n---\n", encoding="utf-8"
            )
            (root / ".agents" / "skills" / "sk1" / "evals" / "suite.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "owner": "sk1",
                        "owner_type": "skill",
                        "trigger_cases": [
                            {"id": "st1", "prompt": "p", "expected_skills": ["sk1"]}
                        ],
                        "behavior_cases": [
                            {"id": "sb1", "target": "sk1", "prompt": "p"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            base_p = root / "base.json"
            base_p.write_text("{}", encoding="utf-8")
            with (
                mock.patch.object(
                    run_agent_eval.eval_agent_setup,
                    "main",
                    return_value=0,
                    autospec=True,
                ) as smock,
                mock.patch.object(
                    run_agent_eval,
                    "run_openai_backend",
                    return_value={
                        "reason": "r",
                        "rules": [],
                        "skills": [],
                        "response": "ok",
                        "commands": [],
                    },
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    run_agent_eval.main(
                        [
                            "--repo-root",
                            str(root),
                            "--skill",
                            "sk1",
                            "--baseline",
                            "base.json",
                            "--tag",
                            "sk",
                            "--backend",
                            "openai",
                        ]
                    ),
                    0,
                )
            passed = smock.call_args[0][0]
            self.assertIn("--skill", passed)
            self.assertIn("--baseline", passed)
            b_res = run_agent_eval._execute_bundle(
                {
                    "trigger_prompts": [{"id": "t0", "prompt": "p"}],
                    "behavior_prompts": [
                        {"id": "b0", "prompt": "p", "case": {"id": "b0"}}
                    ],
                },
                call_candidate=lambda _p, _s: {"response": "ok", "commands": []},
                call_grader=lambda _p, _s: {},
                tag="no_t",
                model="m",
            )
            with mock.patch.object(
                run_agent_eval.agent_eval_telemetry,
                "normalize_telemetry",
                return_value=None,
                autospec=True,
            ):
                b_res = run_agent_eval._execute_bundle(
                    {
                        "trigger_prompts": [{"id": "t0", "prompt": "p"}],
                        "behavior_prompts": [
                            {"id": "b0", "prompt": "p", "case": {"id": "b0"}}
                        ],
                    },
                    call_candidate=lambda _p, _s: {"response": "ok", "commands": []},
                    call_grader=lambda _p, _s: {},
                    tag="no_t2",
                    model="m",
                )
            self.assertNotIn("telemetry", b_res["trigger_predictions"]["t0"])
            self.assertNotIn("telemetry", b_res["behavior_predictions"]["b0"])
            self.assertNotIn("grader_telemetry", b_res["behavior_predictions"]["b0"])


if __name__ == "__main__":
    unittest.main()
