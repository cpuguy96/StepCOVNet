"""Model-tier policy loading and grader model validation for agent evaluations."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

DEFAULT_EVAL_CONFIG_PATH = (
    pathlib.Path(__file__).resolve().parents[2] / "configs" / "agent_eval.json"
)
DEFAULT_GRADER_POLICY: dict[str, Any] = {
    "tier": "pro",
    "effort": "medium",
    "required_model_substrings": ["pro", "neon"],
    "forbidden_model_substrings": ["flash", "helium", "hydrogen", "lite", "mini"],
    "required_effort_substrings": [],
    "backend_defaults": {
        "gemini": "gemini-2.5-pro",
        "openai": "gpt-4o",
        "anthropic": "claude-3-5-sonnet-latest",
    },
}


def load_eval_config(
    config_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Load generic agent-eval model tier policy from ``configs/agent_eval.json``.

    Args:
        config_path: Optional override path to the JSON config file.

    Returns:
        Config dict merged with safe defaults when file or keys are absent.
    """
    path = config_path or DEFAULT_EVAL_CONFIG_PATH
    cfg: dict[str, Any] = {
        "schema_version": 1,
        "candidate": {"tier": "flash", "effort": "high"},
        "grader": dict(DEFAULT_GRADER_POLICY),
    }
    if not path.is_file():
        return cfg
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return cfg
    if isinstance(loaded, dict):
        if isinstance(loaded.get("candidate"), dict):
            cfg["candidate"] = {**cfg["candidate"], **loaded["candidate"]}
        if isinstance(loaded.get("grader"), dict):
            cfg["grader"] = {**cfg["grader"], **loaded["grader"]}
    return cfg


def _has_token(text: str, token: str) -> bool:
    """Return True when ``token`` appears as a delimited segment inside ``text``."""
    return bool(
        re.search(
            rf"(?:^|[^a-z0-9]){re.escape(token.lower())}(?:$|[^a-z0-9])",
            text.lower(),
        )
    )


def resolve_pro_medium_model(
    available_models: list[str],
    *,
    config_path: pathlib.Path | None = None,
) -> str | None:
    """Select a Pro-tier medium-effort model dynamically from a live model list.

    Args:
        available_models: Live model IDs reported by a harness or API.
        config_path: Optional override path to ``configs/agent_eval.json``.

    Returns:
        First matching model ID satisfying the grader policy, or ``None``.
    """
    policy = load_eval_config(config_path)["grader"]
    req_family = [s.lower() for s in policy.get("required_model_substrings", [])]
    forb = [s.lower() for s in policy.get("forbidden_model_substrings", [])]
    req_effort = [s.lower() for s in policy.get("required_effort_substrings", [])]

    for model_id in available_models:
        low = model_id.strip().lower()
        if not low:
            continue
        if any(_has_token(low, bad) for bad in forb):
            continue
        if req_family and not any(_has_token(low, good) for good in req_family):
            continue
        if req_effort and not any(_has_token(low, eff) for eff in req_effort):
            continue
        return model_id.strip()
    return None


def validate_grader_model(
    model_id: str,
    *,
    effort: str = "",
    config_path: pathlib.Path | None = None,
) -> list[str]:
    """Validate an actual resolved grader model string against ``configs/agent_eval.json``.

    Args:
        model_id: Actual resolved model ID recorded from grader execution/transcript.
        effort: Optional explicit effort string (e.g. ``"medium"``) when the API
            passes effort separately from the model ID.
        config_path: Optional override path to ``configs/agent_eval.json``.

    Returns:
        List of policy violation messages (empty when valid).
    """
    policy = load_eval_config(config_path)["grader"]
    clean = model_id.strip()
    if not clean:
        return ["missing resolved grader model ID"]
    low = clean.lower()
    combined = f"{low} {effort.strip().lower()}".strip()
    req_family = [s.lower() for s in policy.get("required_model_substrings", [])]
    forb = [s.lower() for s in policy.get("forbidden_model_substrings", [])]
    req_effort = [s.lower() for s in policy.get("required_effort_substrings", [])]

    errors: list[str] = []
    hit_forb = [bad for bad in forb if _has_token(low, bad)]
    if hit_forb:
        errors.append(
            f"grader model {clean!r} matches forbidden tier token(s) {hit_forb}"
        )
    if req_family and not any(_has_token(low, good) for good in req_family):
        errors.append(
            f"grader model {clean!r} does not match required Pro family tokens {req_family}"
        )
    if req_effort and not any(_has_token(combined, eff) for eff in req_effort):
        errors.append(
            f"grader model {clean!r} (effort={effort!r}) does not match required effort tokens {req_effort}"
        )
    return errors


__all__ = [
    "DEFAULT_EVAL_CONFIG_PATH",
    "DEFAULT_GRADER_POLICY",
    "load_eval_config",
    "resolve_pro_medium_model",
    "validate_grader_model",
]
