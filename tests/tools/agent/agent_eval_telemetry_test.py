from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from tools.agent import agent_eval_telemetry as tele_mod


class TelemetryNormalizationAndTranscriptTest(unittest.TestCase):
    def test_normalize_telemetry_handles_partial_types_and_tool_map(self) -> None:
        self.assertIsNone(tele_mod.normalize_telemetry(None))
        self.assertIsNone(tele_mod.normalize_telemetry({}))
        self.assertIsNone(tele_mod.normalize_telemetry("invalid"))

        norm = tele_mod.normalize_telemetry(
            {
                "turns": 3.0,
                "input_tokens": 1200,
                "output_tokens": 250,
                "cached_tokens": 800,
                "duration_ms": 1432.67,
                "tool_calls_by_name": {"read_file": 2, "run_command": 1},
            }
        )
        self.assertEqual(
            norm,
            {
                "turns": 3,
                "tool_calls": 3,
                "input_tokens": 1200,
                "output_tokens": 250,
                "cached_tokens": 800,
                "duration_ms": 1432.7,
                "tool_calls_by_name": {"read_file": 2, "run_command": 1},
            },
        )

    def test_extract_transcript_telemetry_counts_turns_tokens_tools_and_duration(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tp = pathlib.Path(tmpdir) / "transcript.jsonl"
            lines = [
                json.dumps(
                    {
                        "type": "USER_INPUT",
                        "created_at": "2026-12-13T20:00:00Z",
                        "content": "hello",
                    }
                ),
                "not-valid-json",
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-13T20:00:01Z",
                        "input_tokens": 1000,
                        "cache_read_tokens": 500,
                        "output_tokens": 120,
                        "tool_calls": [
                            {"name": "read_file", "arguments": {}},
                            {"name": "run_command", "arguments": {}},
                        ],
                    }
                ),
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-13T20:00:04.500Z",
                        "input_tokens": 200,
                        "cache_read_tokens": 1500,
                        "output_tokens": 80,
                        "tool_calls": [{"name": "read_file", "arguments": {}}],
                    }
                ),
            ]
            tp.write_text("\n".join(lines) + "\n", encoding="utf-8")

            tele = tele_mod.extract_transcript_telemetry(tp)
            self.assertEqual(tele["turns"], 2)
            self.assertEqual(tele["tool_calls"], 3)
            self.assertEqual(
                tele["tool_calls_by_name"], {"read_file": 2, "run_command": 1}
            )
            self.assertEqual(tele["input_tokens"], 3200)
            self.assertEqual(tele["cached_tokens"], 2000)
            self.assertEqual(tele["output_tokens"], 200)
            self.assertEqual(tele["duration_ms"], 4500.0)

    def test_resolve_and_attach_transcript_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            cid = "11111111-2222-3333-4444-555555555555"
            tp = root / cid / ".system_generated" / "logs" / "transcript.jsonl"
            tp.parent.mkdir(parents=True)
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
                                "created_at": "2026-12-13T20:00:02Z",
                                "input_tokens": 400,
                                "cache_read_tokens": 100,
                                "output_tokens": 50,
                                "tool_calls": [{"name": "read_file"}],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                tele_mod.resolve_transcript_path(cid, brain_root=root),
                tp,
            )
            self.assertEqual(
                tele_mod.resolve_transcript_path(str(root / cid)),
                tp,
            )
            with self.assertRaises(FileNotFoundError):
                tele_mod.resolve_transcript_path("missing-id", brain_root=root)

            preds = {
                "trigger_predictions": {"t1": {"rules": [], "skills": []}},
                "behavior_predictions": {"b1": {"response": "ok", "commands": []}},
            }
            updated = tele_mod.attach_transcript_telemetry(
                preds,
                {"triggers:t1": str(tp), "b1": cid},
                brain_root=root,
            )
            self.assertEqual(updated, 2)
            self.assertEqual(
                preds["trigger_predictions"]["t1"]["telemetry"]["turns"], 1
            )
            self.assertEqual(
                preds["behavior_predictions"]["b1"]["telemetry"]["input_tokens"], 500
            )
            with self.assertRaises(KeyError):
                tele_mod.attach_transcript_telemetry(
                    preds, {"missing": str(tp)}, brain_root=root
                )
            with self.assertRaises(KeyError):
                tele_mod.attach_transcript_telemetry(
                    preds, {"triggers:nope": str(tp)}, brain_root=root
                )
            with self.assertRaises(KeyError):
                tele_mod.attach_transcript_telemetry(
                    preds, {"behavior:nope": str(tp)}, brain_root=root
                )
            updated_beh = tele_mod.attach_transcript_telemetry(
                preds, {"behavior:b1": str(tp), "t1": str(tp)}, brain_root=root
            )
            self.assertEqual(updated_beh, 2)

    def test_transcript_edge_cases_and_partial_metrics_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tp = pathlib.Path(tmpdir) / "sparse.jsonl"
            tp.write_text(
                "\n".join(
                    [
                        "",
                        "[]",
                        json.dumps(
                            {
                                "type": "PLANNER_RESPONSE",
                                "created_at": "bad-timestamp",
                                "input_tokens": 100,
                                "output_tokens": 20,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            tele = tele_mod.extract_transcript_telemetry(tp)
            self.assertEqual(tele["turns"], 1)
            self.assertEqual(tele["duration_ms"], 0.0)

        empty_sum = tele_mod.summarize_telemetry({"behavior:empty": {}})
        self.assertEqual(empty_sum["cases_with_telemetry"], 0)
        partial_base = tele_mod.summarize_telemetry(
            {"behavior:b1": {"duration_ms": 1000.0}}
        )
        partial_cand = tele_mod.summarize_telemetry(
            {"behavior:b1": {"duration_ms": 500.0}}
        )
        diff_partial = tele_mod.diff_telemetry(partial_base, partial_cand)
        self.assertEqual(diff_partial["compared_metrics"], ["duration_ms"])
        self.assertEqual(diff_partial["better"], ["duration_ms"])
        self.assertFalse(diff_partial["regressed"])
        md = "\n".join(tele_mod.format_telemetry_markdown(partial_cand, diff_partial))
        self.assertIn("PASS (same or better", md)


class TelemetrySummaryAndEfficiencyDiffTest(unittest.TestCase):
    def test_summarize_and_diff_flags_pareto_worse_and_allows_same_or_tradeoff(
        self,
    ) -> None:
        base_summary = tele_mod.summarize_telemetry(
            {
                "behavior:b1": {
                    "turns": 2,
                    "tool_calls": 4,
                    "input_tokens": 1000,
                    "output_tokens": 200,
                    "cached_tokens": 400,
                    "duration_ms": 2000.0,
                    "tool_calls_by_name": {"read_file": 3, "run_command": 1},
                }
            }
        )
        self.assertEqual(base_summary["cases_with_telemetry"], 1)
        self.assertEqual(base_summary["metrics"]["total_tokens"]["total"], 1200)

        # All metrics worse -> regressed=True, all_worse=True, pareto_worse=True.
        all_worse = tele_mod.summarize_telemetry(
            {
                "behavior:b1": {
                    "turns": 3,
                    "tool_calls": 6,
                    "input_tokens": 1300,
                    "output_tokens": 260,
                    "duration_ms": 2800.0,
                }
            }
        )
        diff_worse = tele_mod.diff_telemetry(base_summary, all_worse)
        self.assertTrue(diff_worse["all_worse"])
        self.assertTrue(diff_worse["pareto_worse"])
        self.assertTrue(diff_worse["regressed"])
        self.assertEqual(
            diff_worse["worse"],
            ["turns", "tool_calls", "input_tokens", "output_tokens", "duration_ms"],
        )

        # Single-shot: turns/tool_calls same, but tokens & duration all worse -> regressed=True.
        single_worse = tele_mod.summarize_telemetry(
            {
                "behavior:b1": {
                    "turns": 2,
                    "tool_calls": 4,
                    "input_tokens": 1200,
                    "output_tokens": 260,
                    "duration_ms": 2600.0,
                }
            }
        )
        diff_single = tele_mod.diff_telemetry(base_summary, single_worse)
        self.assertFalse(diff_single["all_worse"])
        self.assertTrue(diff_single["pareto_worse"])
        self.assertTrue(diff_single["regressed"])

        # Same within tiny noise tolerance -> regressed=False.
        within_tol = tele_mod.summarize_telemetry(
            {
                "behavior:b1": {
                    "turns": 2,
                    "tool_calls": 4,
                    "input_tokens": 1010,
                    "output_tokens": 202,
                    "duration_ms": 2050.0,
                }
            }
        )
        diff_same = tele_mod.diff_telemetry(base_summary, within_tol)
        self.assertFalse(diff_same["regressed"])
        self.assertEqual(diff_same["worse"], [])

        # Trade-off: input_tokens slightly higher, but turns/tool_calls/duration better -> PASS.
        tradeoff = tele_mod.summarize_telemetry(
            {
                "behavior:b1": {
                    "turns": 1,
                    "tool_calls": 2,
                    "input_tokens": 1150,
                    "output_tokens": 180,
                    "duration_ms": 1400.0,
                }
            }
        )
        diff_trade = tele_mod.diff_telemetry(base_summary, tradeoff)
        self.assertFalse(diff_trade["regressed"])
        self.assertIn("turns", diff_trade["better"])
        self.assertIn("input_tokens", diff_trade["worse"])

        # Markdown formatting includes telemetry and diff verdict.
        md = "\n".join(tele_mod.format_telemetry_markdown(all_worse, diff_worse))
        self.assertIn("## Efficiency telemetry", md)
        self.assertIn("FAIL (efficiency regressed", md)
        self.assertIn("`input_tokens`", md)

    def test_grader_model_policy_resolution_and_validation(self) -> None:
        live_models = [
            "gemini-4-helium-tiered-high",
            "gemini-4-helium-tiered-xhigh",
            "gemini-4-neon-high",
            "gemini-4-neon-medium",
        ]
        self.assertEqual(
            tele_mod.resolve_pro_medium_model(live_models),
            "gemini-4-neon-high",
        )
        # Future model generation resolves with zero code changes.
        self.assertEqual(
            tele_mod.resolve_pro_medium_model(
                ["gemini-5-flash-high", "gemini-5-pro-medium", "gemini-5-pro-high"]
            ),
            "gemini-5-pro-medium",
        )
        self.assertEqual(tele_mod.validate_grader_model("gemini-4-neon-medium"), [])
        self.assertEqual(tele_mod.validate_grader_model("gemini-4-neon-high"), [])
        self.assertEqual(
            tele_mod.validate_grader_model("gemini-2.5-pro", effort="medium"), []
        )
        helium_errs = tele_mod.validate_grader_model("gemini-4-helium-tiered-xhigh")
        self.assertTrue(any("forbidden" in e for e in helium_errs))
        flash_errs = tele_mod.validate_grader_model("gemini-2.5-flash")
        self.assertTrue(any("forbidden" in e for e in flash_errs))
        self.assertIsNone(tele_mod.resolve_pro_medium_model([]))
        self.assertEqual(
            tele_mod.resolve_pro_medium_model(["gemini-5-pro-high"]),
            "gemini-5-pro-high",
        )
        # Validate non-pro / wrong-effort / missing-model / bad config edge cases.
        self.assertTrue(tele_mod.validate_grader_model(""))
        self.assertEqual(
            tele_mod.validate_grader_model("gemini-2.5-pro", effort="low"), []
        )
        self.assertTrue(tele_mod.validate_grader_model("custom-model"))
        with self.assertRaises(FileNotFoundError):
            tele_mod.extract_transcript_telemetry(pathlib.Path("/no/such/file.jsonl"))
        with tempfile.TemporaryDirectory() as tmp:
            bad_cfg = pathlib.Path(tmp) / "bad.json"
            bad_cfg.write_text("{bad", encoding="utf-8")
            self.assertEqual(
                tele_mod.load_eval_config(bad_cfg)["grader"]["tier"], "pro"
            )
            # Missing config falls back to defaults.
            self.assertEqual(
                tele_mod.load_eval_config(pathlib.Path(tmp) / "missing.json")["grader"][
                    "tier"
                ],
                "pro",
            )
            # Non-dict JSON and partial sections.
            list_cfg = pathlib.Path(tmp) / "list.json"
            list_cfg.write_text("[]", encoding="utf-8")
            self.assertEqual(
                tele_mod.load_eval_config(list_cfg)["grader"]["tier"], "pro"
            )
            empty_obj_cfg = pathlib.Path(tmp) / "empty.json"
            empty_obj_cfg.write_text("{}", encoding="utf-8")
            self.assertEqual(
                tele_mod.load_eval_config(empty_obj_cfg)["grader"]["tier"], "pro"
            )
            cand_only_cfg = pathlib.Path(tmp) / "cand.json"
            cand_only_cfg.write_text(
                json.dumps({"candidate": {"tier": "pro"}}), encoding="utf-8"
            )
            self.assertEqual(
                tele_mod.load_eval_config(cand_only_cfg)["candidate"]["tier"], "pro"
            )
            # Required effort substring rejects missing effort in resolve & validate.
            eff_cfg = pathlib.Path(tmp) / "eff.json"
            eff_cfg.write_text(
                json.dumps(
                    {
                        "grader": {
                            "required_model_substrings": ["pro"],
                            "forbidden_model_substrings": ["flash"],
                            "required_effort_substrings": ["medium"],
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                tele_mod.resolve_pro_medium_model(
                    [
                        "",
                        "gemini-2.5-flash",
                        "custom-model",
                        "gemini-2.5-pro-high",
                        "gemini-2.5-pro-medium",
                    ],
                    config_path=eff_cfg,
                ),
                "gemini-2.5-pro-medium",
            )
            eff_errs = tele_mod.validate_grader_model(
                "gemini-2.5-pro-high", effort="low", config_path=eff_cfg
            )
            self.assertTrue(any("required effort" in e for e in eff_errs))
            # _parse_iso edge cases: empty/non-str, naive timestamp.
            self.assertIsNone(tele_mod._parse_iso(None))
            self.assertIsNotNone(tele_mod._parse_iso("2026-12-01T12:00:00"))
            # normalize_telemetry edge cases: blank/bool tool count, model string.
            norm = tele_mod.normalize_telemetry(
                {
                    "tool_calls_by_name": {"": 1, "read_file": 2, "bad": True},
                    "model": "gemini-2.5-pro",
                }
            )
            self.assertEqual(
                norm,
                {
                    "tool_calls_by_name": {"read_file": 2},
                    "tool_calls": 2,
                    "model": "gemini-2.5-pro",
                },
            )
            self.assertIsNone(
                tele_mod.normalize_telemetry({"tool_calls_by_name": {"": 1}})
            )
            # Transcript with model string and non-dict tool_call entry.
            tp_m = pathlib.Path(tmp) / "m.jsonl"
            tp_m.write_text(
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "model": "gemini-2.5-pro",
                        "input_tokens": 10,
                        "tool_calls": ["not-a-dict", {"name": "read_file"}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                tele_mod.extract_transcript_telemetry(tp_m)["model"], "gemini-2.5-pro"
            )
            empty_tp = pathlib.Path(tmp) / "e.jsonl"
            empty_tp.write_text("", encoding="utf-8")
            self.assertEqual(tele_mod.resolve_transcript_path(str(empty_tp)), empty_tp)

    def test_agent_eval_policy_submodule_facade_parity(self) -> None:
        from tools.agent import agent_eval_policy

        self.assertIs(
            tele_mod.DEFAULT_EVAL_CONFIG_PATH,
            agent_eval_policy.DEFAULT_EVAL_CONFIG_PATH,
        )
        self.assertIs(
            tele_mod.DEFAULT_GRADER_POLICY,
            agent_eval_policy.DEFAULT_GRADER_POLICY,
        )
        self.assertIs(tele_mod.load_eval_config, agent_eval_policy.load_eval_config)
        self.assertIs(
            tele_mod.resolve_pro_medium_model,
            agent_eval_policy.resolve_pro_medium_model,
        )
        self.assertIs(
            tele_mod.validate_grader_model,
            agent_eval_policy.validate_grader_model,
        )


if __name__ == "__main__":
    unittest.main()
