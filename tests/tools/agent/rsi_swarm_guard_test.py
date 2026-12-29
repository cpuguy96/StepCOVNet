from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

from tools.agent import rsi_hook, rsi_swarm_guard

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ("empty", "")),
        ("   ", ("empty", "")),
        ("gemini-4-neon-high", ("neon", "high")),
        ("gemini-4-neon-medium", ("neon", "medium")),
        ("gemini-4-neon-xhigh", ("neon", "xhigh")),
        ("gemini-neon-low", ("neon", "low")),
        ("Gemini Neon (High)", ("neon", "high")),
        ("Gemini 4 Neon (Medium)", ("neon", "medium")),
        ("gemini-helium-low", ("helium", "low")),
        ("gemini-4-helium-high", ("helium", "high")),
        ("gemini-4-helium-tiered-high", ("helium", "high")),
        ("gemini-helium-tiered-xhigh", ("helium", "xhigh")),
        ("Gemini Helium (Medium)", ("helium", "medium")),
        ("gemini-4-carbon-high", ("carbon", "")),
        ("Gemini Carbon (Medium)", ("carbon", "")),
        ("Orchestrator (Carbon)", ("carbon", "")),
        ("claude-sonnet-5-5-high", ("third_party", "")),
        ("Claude Opus 5.5 (High)", ("third_party", "")),
        ("gpt-5", ("third_party", "")),
        ("gemini-4-hydrogen-high", ("other", "")),
        ("gemini-4-neon", ("other", "")),
        ("gemini-pro-orchestrator", ("other", "")),
    ],
)
def test_classify_swarm_model(raw: str, expected: tuple[str, str]) -> None:
    assert rsi_swarm_guard.classify_swarm_model(raw) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("monitor", True),
        ("monitor-2", True),
        ("monitor_1", True),
        ("perf-watch", True),
        ("perf-watch-3", True),
        ("perf_watch", True),
        ("perf_watch_2", True),
        ("lane", True),
        ("lane-l4", True),
        ("lane_tpu", True),
        ("coder-1", False),
        ("coder-perf", False),
        ("verifier", False),
        ("researcher", False),
        ("analyst", False),
        ("coordinator", False),
    ],
)
def test_is_helium_locked_role(name: str, expected: bool) -> None:
    assert rsi_swarm_guard.is_helium_locked_role(name) is expected


def test_swarm_non_model_actions_are_allowed() -> None:
    for action in ("status", "models", "kill", "title"):
        out = rsi_swarm_guard.check_swarm_tool_use({"action": action})
        assert out == {"decision": "allow"}


def test_swarm_add_requires_explicit_model_and_bans_carbon_and_third_party() -> None:
    missing = rsi_swarm_guard.check_swarm_tool_use(
        {"action": "add", "name": "coder-1", "brief": "Implement fix"}
    )
    assert missing["decision"] == "deny"
    assert "SWARM-MODEL-REQUIRED" in missing["reason"]

    carbon = rsi_swarm_guard.check_swarm_tool_use(
        {
            "action": "add",
            "name": "coder-1",
            "model": "gemini-4-carbon-high",
            "brief": "Implement fix",
        }
    )
    assert carbon["decision"] == "deny"
    assert "SWARM-NO-CARBON" in carbon["reason"]

    claude = rsi_swarm_guard.check_swarm_tool_use(
        {
            "action": "add",
            "name": "coder-1",
            "model": "claude-sonnet-5-5-high",
            "brief": "Implement fix",
        }
    )
    assert claude["decision"] == "deny"
    assert "SWARM-NO-THIRD-PARTY" in claude["reason"]

    hydrogen = rsi_swarm_guard.check_swarm_tool_use(
        {
            "action": "add",
            "name": "coder-1",
            "model": "gemini-4-hydrogen-high",
            "brief": "Implement fix",
        }
    )
    assert hydrogen["decision"] == "deny"
    assert "SWARM-MODEL-BANNED" in hydrogen["reason"]


def test_swarm_add_neon_guards_roles_fork_xhigh_markdown_and_tasks() -> None:
    for locked_args in (
        {
            "action": "add",
            "name": "perf-watch-2",
            "model": "gemini-4-neon-medium",
            "brief": "Neon need: monitor logs",
        },
        {
            "action": "add",
            "name": "lane-l4",
            "model": "gemini-4-neon-high",
            "brief": "Neon need: launch colab",
        },
        {
            "action": "add",
            "name": "lane",
            "n": 2,
            "model": "gemini-4-neon-high",
            "brief": "Neon need: launch lanes",
        },
        {
            "action": "add",
            "fork": "perf-watch",
            "model": "gemini-4-neon-high",
            "brief": "Neon need: fork watcher",
        },
    ):
        res = rsi_swarm_guard.check_swarm_tool_use(locked_args)
        assert res["decision"] == "deny"
        assert "SWARM-NEON-LOCKED-ROLE" in res["reason"]

    worker_xhigh = rsi_swarm_guard.check_swarm_tool_use(
        {
            "action": "add",
            "name": "verifier-math",
            "model": "gemini-4-neon-xhigh",
            "brief": "Neon need: audit loss math",
        }
    )
    assert worker_xhigh["decision"] == "deny"
    assert "SWARM-WORKER-NO-XHIGH" in worker_xhigh["reason"]

    for bad_brief_args in (
        {
            "action": "add",
            "name": "verifier-math",
            "model": "gemini-4-neon-high",
            "brief": "Audit Stage-1 tempo_octave_aug PR diff.",
        },
        {
            "action": "add",
            "name": "verifier-math",
            "model": "gemini-4-neon-high",
            "brief": "**Neon need:**",
        },
        {
            "action": "add",
            "name": "verifier",
            "model": "gemini-4-neon-high",
            "tasks": ["Neon need: audit PR1", "Audit PR2 without reason"],
        },
        {
            "action": "add",
            "name": "verifier",
            "model": "gemini-4-neon-high",
            "tasks": ["", "   "],
        },
    ):
        res = rsi_swarm_guard.check_swarm_tool_use(bad_brief_args)
        assert res["decision"] == "deny"
        assert "SWARM-NEON-NEED-REQUIRED" in res["reason"]

    for valid_neon_args in (
        {
            "action": "add",
            "name": "verifier-math",
            "model": "gemini-4-neon-high",
            "brief": (
                "Neon need: pre-merge audit of coupled Stage-1/Stage-2 aux alignment "
                "and OOD firewall before 2h L4 wave. Retire after verdict."
            ),
        },
        {
            "action": "add",
            "name": "verifier-md",
            "model": "gemini-4-neon-high",
            "brief": "**Neon need**: audit Stage-1 loss math before L4 wave.",
        },
        {
            "action": "add",
            "name": "verifier-code",
            "model": "gemini-4-neon-medium",
            "brief": "`Neon need`: stalled 2x on KV-cache shape bug.",
        },
        {
            "action": "add",
            "name": "verifier",
            "model": "gemini-4-neon-high",
            "tasks": [
                "Neon need: audit PR1 math",
                {"brief": "Neon need: audit PR2 OOD firewall"},
                "",
            ],
        },
    ):
        assert rsi_swarm_guard.check_swarm_tool_use(valid_neon_args) == {
            "decision": "allow"
        }

    valid_helium = rsi_swarm_guard.check_swarm_tool_use(
        {
            "action": "add",
            "name": "perf-watch",
            "model": "gemini-helium-low",
            "brief": "Watch live logs and post 15m telemetry.",
        }
    )
    assert valid_helium == {"decision": "allow"}


def test_swarm_model_switch_rules_for_coordinator_all_and_workers() -> None:
    assert rsi_swarm_guard.check_swarm_tool_use(
        {"action": "model", "name": "coordinator", "model": "gemini-4-neon-xhigh"}
    ) == {"decision": "allow"}
    assert rsi_swarm_guard.check_swarm_tool_use(
        {"action": "model", "model": "gemini-4-neon-high"}
    ) == {"decision": "allow"}

    missing_model = rsi_swarm_guard.check_swarm_tool_use(
        {"action": "model", "name": "coder-1"}
    )
    assert missing_model["decision"] == "deny"
    assert "SWARM-MODEL-REQUIRED" in missing_model["reason"]

    all_neon = rsi_swarm_guard.check_swarm_tool_use(
        {"action": "model", "name": "all", "model": "gemini-4-neon-medium"}
    )
    assert all_neon["decision"] == "deny"
    assert "SWARM-NEON-LOCKED-ROLE" in all_neon["reason"]

    locked_switch = rsi_swarm_guard.check_swarm_tool_use(
        {"action": "model", "name": "monitor-2", "model": "gemini-4-neon-medium"}
    )
    assert locked_switch["decision"] == "deny"
    assert "SWARM-NEON-LOCKED-ROLE" in locked_switch["reason"]

    worker_xhigh_switch = rsi_swarm_guard.check_swarm_tool_use(
        {"action": "model", "name": "coder-1", "model": "gemini-4-neon-xhigh"}
    )
    assert worker_xhigh_switch["decision"] == "deny"
    assert "SWARM-WORKER-NO-XHIGH" in worker_xhigh_switch["reason"]

    assert rsi_swarm_guard.check_swarm_tool_use(
        {"action": "model", "name": "all", "model": "gemini-helium-medium"}
    ) == {"decision": "allow"}

    assert rsi_swarm_guard.check_swarm_tool_use(
        {"action": "model", "name": "researcher", "model": "gemini-4-neon-high"}
    ) == {"decision": "allow"}
    assert rsi_swarm_guard.check_swarm_tool_use(
        {"action": "model", "name": "researcher", "model": "gemini-helium-high"}
    ) == {"decision": "allow"}

    coord_carbon = rsi_swarm_guard.check_swarm_tool_use(
        {"action": "model", "name": "coordinator", "model": "gemini-4-carbon-high"}
    )
    assert coord_carbon["decision"] == "deny"
    assert "SWARM-NO-CARBON" in coord_carbon["reason"]


def test_invoke_subagent_blocks_carbon_and_third_party_allows_neon_helium_aliases() -> (
    None
):
    for allowed in (
        "",
        "inherit",
        "pro",
        "flash",
        "flash_lite",
        "Gemini Neon (High)",
        "Gemini Neon (Medium)",
        "Gemini Neon (XHigh)",
        "Gemini Helium (High)",
        "Gemini Hydrogen (High)",
        "Orchestrator (Neon)",
    ):
        assert rsi_swarm_guard.check_subagent_tool_use({"Model": allowed}) == {
            "decision": "allow"
        }

    for banned, tag in (
        ("Gemini Carbon (High)", "SUBAGENT-NO-CARBON"),
        ("Orchestrator (Carbon)", "SUBAGENT-NO-CARBON"),
        ("claude-sonnet-5-5-high", "SUBAGENT-NO-THIRD-PARTY"),
        ("gpt-5", "SUBAGENT-NO-THIRD-PARTY"),
        ("unknown-custom-model", "SUBAGENT-MODEL-BANNED"),
    ):
        res = rsi_swarm_guard.check_subagent_tool_use({"Model": banned})
        assert res["decision"] == "deny"
        assert tag in res["reason"]


def test_hooks_json_and_rsi_hook_cli_enforce_swarm_and_subagent_guards() -> None:
    hooks = json.loads(
        (_REPO_ROOT / ".agents" / "hooks.json").read_text(encoding="utf-8")
    )
    matcher = hooks["stepcovnet-proactive-rsi"]["PreToolUse"][0]["matcher"]
    assert "swarm" in matcher
    assert "invoke_subagent" in matcher
    assert "run_command" in matcher

    assert (
        rsi_hook.dispatch_hook(
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "name": "swarm",
                    "args": {
                        "action": "add",
                        "name": "coder-1",
                        "model": "gemini-4-carbon-high",
                        "brief": "x",
                    },
                },
            }
        )["decision"]
        == "deny"
    )

    assert (
        rsi_hook.dispatch_hook(
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "name": "invoke_subagent",
                    "args": {"Model": "Gemini Carbon (High)"},
                },
            }
        )["decision"]
        == "deny"
    )

    # Unmocked CLI subprocess roundtrip through scripts/rsi_hook.py.
    payload = json.dumps(
        {
            "hookEventName": "PreToolUse",
            "toolCall": {
                "name": "swarm",
                "args": {
                    "action": "add",
                    "name": "lane-gpu",
                    "model": "gemini-4-neon-high",
                    "brief": "Neon need: launch training",
                },
            },
        }
    )
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "rsi_hook.py")],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["decision"] == "deny"
    assert "SWARM-NEON-LOCKED-ROLE" in out["reason"]
