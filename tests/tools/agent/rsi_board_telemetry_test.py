from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest

from tools.agent import rsi_burn_policy

_HOOK_SCRIPT = pathlib.Path(__file__).resolve().parents[3] / "scripts" / "rsi_hook.py"


def _detect(text: str, *, seq: int = 878) -> tuple[list[str], int]:
    return rsi_burn_policy.detect_board_telemetry_warnings(
        {
            "type": "GENERIC",
            "content": json.dumps(
                {
                    "messages": [
                        {"seq": seq, "agent": "perf-watch-15", "text": text},
                    ]
                }
            ),
        }
    )


def _write_board_transcript(
    root: pathlib.Path, name: str, text: str, *, seq: int = 900
) -> pathlib.Path:
    board_payload = json.dumps(
        {
            "messages": [{"seq": seq, "agent": "perf-watch-9", "text": text}],
            "head": seq,
        }
    )
    coord_tp = root / f"{name}.jsonl"
    rows = [
        {"step_index": 0, "type": "USER_INPUT", "content": "/swarm go"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [{"id": "c-rb", "name": "read_board", "args": {}}],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "tool_call_id": "c-rb",
            "content": board_payload,
        },
    ]
    coord_tp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return coord_tp


class RsiBoardTelemetryTest(unittest.TestCase):
    """Covers slash-chain board tags, ratchet negation, latency, and CLI hooks."""

    def test_slash_chain_and_ratchet_negated_lines(self) -> None:
        negated_lines = (
            "0 `[WARN]`/`[META-WARN]`/`[STALE-AXIS]`/`[BLOCK]`",
            "0 [WARN]/[META-WARN]/[STALE-AXIS]/[BLOCK]",
            "0 **[WARN]**/**[STALE-AXIS]**/**[BLOCK]**",
            "0 [WARN] / [STALE-AXIS]",
            "0 [META-WARN: foo]/[STALE-AXIS]",
            "0 [WARN]/[STALE-AXIS], ok",
            "0 [WARN]/[STALE-AXIS]; healthy",
            "| 0 [WARN]/[STALE-AXIS] |",
            "ratchet: 0 [STALE-AXIS]",
            "ratchet: 0 [WARN]/[STALE-AXIS]",
            "Status: 0 `[WARN]`/`[META-WARN]`/`[STALE-AXIS]`/`[BLOCK]`; "
            "ratchet: 0 [STALE-AXIS]",
            "Status: 0 [WARN]; ratchet: 0",
            "Status: 0 [WARN]; ratchet: 0; ok",
            "- **Alarms:** 0 `[STALE-AXIS]`",
            "**Alarms:** 0 `[STALE-AXIS]`",
            "**Alarms**: 0 `[WARN]`",
            "- *Alarms:* 0 `[BURN-WARN]`",
            "- **Alarms:** `0` `[STALE-AXIS]`",
            "- **Alarms:** 0 `[WARN]`/`[STALE-AXIS]`",
            "Status: 0 [WARN]; **Ratchet:** 0 [STALE-AXIS]",
        )
        for line in negated_lines:
            with self.subTest(negated=line):
                self.assertEqual(_detect(line), ([], -1))

    def test_slash_chain_unknown_tags_mixed_and_nonzero_still_trigger(self) -> None:
        active_cases = (
            (
                "[BURN-WARN] lane-gpu-11 avg_ctx=129K > 120K; "
                "0 [WARN]/[STALE-AXIS]/[BLOCK]",
                ["BURN_WARN"],
            ),
            (
                "[BURN-WARN] lane-gpu-11 avg_ctx=129K > 120K; "
                "0 `[WARN]`/`[META-WARN]`/`[STALE-AXIS]`/`[BLOCK]`",
                ["BURN_WARN"],
            ),
            ("[BURN-WARN] real issue; ratchet: 0 [STALE-AXIS]", ["BURN_WARN"]),
            ("0 [WARN]/[STALE-AXIS], 1 [BURN-WARN]", ["BURN_WARN"]),
            ("1 [WARN]/[BLOCK]", ["PERF_OR_BLOCK_WARN"]),
            ("1 [WARN]/[STALE-AXIS]", ["STALE_AXIS", "PERF_OR_BLOCK_WARN"]),
            ("2 [STALE-AXIS]", ["STALE_AXIS"]),
            ("0 [WARN]/[STALE-AXIS] stalled", ["STALE_AXIS", "PERF_OR_BLOCK_WARN"]),
            ("0 [WARN]/foo/[STALE-AXIS]", ["STALE_AXIS", "PERF_OR_BLOCK_WARN"]),
            ("0 [WARN]/1 [STALE-AXIS]", ["STALE_AXIS", "PERF_OR_BLOCK_WARN"]),
            ("gpu_util: 0 [PERF WARNING]/[BLOCK]", ["PERF_OR_BLOCK_WARN"]),
            ("ratchet: 1 [STALE-AXIS]", ["STALE_AXIS"]),
            ("ratchet: 0 [STALE-AXIS] drift", ["STALE_AXIS"]),
            ("Status: 0 [WARN]; ratchet: 1 [STALE-AXIS]", ["STALE_AXIS"]),
            ("Status: 0 [WARN]; ratchet: 0 drift", ["PERF_OR_BLOCK_WARN"]),
            ("0 [lane-0]/[WARN]", ["PERF_OR_BLOCK_WARN"]),
            ("0 [gpu0]/[PERF WARNING]", ["PERF_OR_BLOCK_WARN"]),
            ("Status: 0 [job crashed]/[BLOCK]", ["PERF_OR_BLOCK_WARN"]),
            ("0 [WARN]/[foo bar]", ["PERF_OR_BLOCK_WARN"]),
            ("0 / [WARN]", ["PERF_OR_BLOCK_WARN"]),
            ("1 [WARN]/[STALE-AXIS]=0", ["PERF_OR_BLOCK_WARN"]),
            ("Status: 0 [WARN]; alarms: 1 **OOM crash**", ["PERF_OR_BLOCK_WARN"]),
            ("Status: 0 [WARN]; alarms: 0 `timeout`", ["PERF_OR_BLOCK_WARN"]),
            ("Status: 0 [WARN]; ratchet: 1 `OOM`", ["PERF_OR_BLOCK_WARN"]),
            ("Status: 0 [WARN]; status: 1 **DOWN**", ["PERF_OR_BLOCK_WARN"]),
            (
                "0 [WARN]/[META-WARN: ok] / [BLOCK]; 1 *fail*",
                ["META_WARN", "PERF_OR_BLOCK_WARN"],
            ),
            ("0 [WARN]/[META-WARN: [WARN]]", ["META_WARN", "PERF_OR_BLOCK_WARN"]),
            ("- **Alarms:** 1 `[STALE-AXIS]`", ["STALE_AXIS"]),
            ("- **Alarms:** 2 `[WARN]`", ["PERF_OR_BLOCK_WARN"]),
            ("- **Alarms:** `[STALE-AXIS]`", ["STALE_AXIS"]),
            ("- **Alarms:** 0 `[STALE-AXIS]` drift", ["STALE_AXIS"]),
            ("- **Alarms:** 0 `[STALE-AXIS]`, 1 `[BURN-WARN]`", ["BURN_WARN"]),
            ("Status: 0 [WARN]; **Ratchet:** 1 [STALE-AXIS]", ["STALE_AXIS"]),
        )
        for line, expected in active_cases:
            with self.subTest(active=line):
                self.assertEqual(_detect(line), (expected, 878))

    def test_adversarial_slash_chain_is_linear_time(self) -> None:
        clean_400 = "0 " + "[WARN]/" * 400 + "[BLOCK]"
        clean_2000 = "0 " + "[WARN]/" * 2000 + "[BLOCK]"
        backtick_storm = "0 " + ("`" * 20_000) + "x [WARN]"
        t0 = time.perf_counter()
        self.assertEqual(_detect(clean_400), ([], -1))
        self.assertEqual(_detect(clean_2000), ([], -1))
        self.assertEqual(_detect(backtick_storm), (["PERF_OR_BLOCK_WARN"], 878))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 200.0)

    def test_rsi_hook_cli_pre_invocation_and_swarm_wait_gate(self) -> None:
        cases = (
            (
                "clean",
                "Status: 0 `[WARN]`/`[META-WARN]`/`[STALE-AXIS]`/`[BLOCK]`; "
                "ratchet: 0 [STALE-AXIS]",
                False,
            ),
            (
                "mixed",
                "[BURN-WARN] lane-gpu-11 avg_ctx=129K > 120K; "
                "0 [WARN]/[STALE-AXIS]/[BLOCK]",
                True,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for name, text, expect_warn in cases:
                coord_tp = _write_board_transcript(root, name, text)
                with self.subTest(event="PreInvocation", case=name):
                    proc = subprocess.run(
                        [sys.executable, str(_HOOK_SCRIPT)],
                        input=json.dumps(
                            {
                                "hookEventName": "PreInvocation",
                                "conversationId": f"cli-{name}",
                                "transcriptPath": str(coord_tp),
                                "artifactDirectoryPath": str(root / f"art-{name}"),
                            }
                        ),
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    out = json.loads(proc.stdout)
                    if expect_warn:
                        msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
                        self.assertIn("[RSI-HOOK:SWARM-TELEMETRY-WARN", msg)
                        self.assertIn("BURN_WARN", msg)
                        self.assertNotIn("STALE_AXIS", msg)
                        self.assertNotIn("PERF_OR_BLOCK_WARN", msg)
                    else:
                        self.assertEqual(out, {})

                with self.subTest(event="PreToolUse", case=name):
                    proc = subprocess.run(
                        [sys.executable, str(_HOOK_SCRIPT)],
                        input=json.dumps(
                            {
                                "hookEventName": "PreToolUse",
                                "transcriptPath": str(coord_tp),
                                "toolCall": {
                                    "name": "swarm_wait",
                                    "args": {"since": 900},
                                },
                            }
                        ),
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    out = json.loads(proc.stdout)
                    if expect_warn:
                        self.assertEqual(out["decision"], "deny")
                        self.assertIn("[RSI-HOOK:NO-RECEIPT-THEATER", out["reason"])
                        self.assertIn("BURN_WARN", out["reason"])
                        self.assertNotIn("STALE_AXIS", out["reason"])
                        self.assertNotIn("PERF_OR_BLOCK_WARN", out["reason"])
                    else:
                        self.assertEqual(out, {"decision": "allow"})


if __name__ == "__main__":
    unittest.main()
