"""API and CLI backend callers for ``scripts/run_agent_eval.py``."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

from tools.agent import agent_eval_telemetry

JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*\r?\n?(.*?)\r?\n?```",
    re.DOTALL | re.IGNORECASE,
)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model text or a markdown code fence.

    Args:
        raw_text: Raw model response string.

    Returns:
        Parsed JSON object dict.

    Raises:
        ValueError: If no valid JSON object can be parsed from ``raw_text``.
    """
    candidate = raw_text.strip()
    fence = JSON_FENCE_RE.search(candidate)
    if fence:
        candidate = fence.group(1).strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(
                f"Expected JSON object in response: {raw_text!r}"
            ) from None
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON object in response: {raw_text!r}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


def _post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Send an HTTP POST request with a JSON body and parse the JSON response.

    Args:
        url: Destination HTTPS endpoint URL.
        headers: HTTP request headers.
        payload: Request body dictionary serialized as UTF-8 JSON.
        timeout_sec: Socket timeout in seconds.

    Returns:
        Parsed JSON response object.

    Raises:
        RuntimeError: If the HTTP request fails or returns non-JSON text.
    """
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling {url}: {exc.reason}") from exc
    return extract_json_object(raw)


def _record_telemetry(
    telemetry_out: dict[str, Any] | None,
    raw: dict[str, Any],
) -> None:
    """Write normalized telemetry into ``telemetry_out`` when provided."""
    if telemetry_out is None:
        return
    normalized = agent_eval_telemetry.normalize_telemetry(raw)
    if normalized:
        telemetry_out.clear()
        telemetry_out.update(normalized)


def run_cmd_backend(
    prompt: str,
    schema: dict[str, Any],
    cmd: str,
    *,
    cwd: pathlib.Path,
    subprocess_mod: Any = subprocess,
    telemetry_out: dict[str, Any] | None = None,
    effort: str = "",
    role: str = "",
) -> dict[str, Any]:
    """Invoke a shell/CLI backend passing ``prompt`` on stdin and schema in env.

    Args:
        prompt: Prompt text sent to the subprocess stdin.
        schema: JSON Schema passed to the subprocess in ``EVAL_SCHEMA_JSON``.
        cmd: Shell command template or CLI executable invoked via ``subprocess.run``.
        cwd: Working directory for the command.
        subprocess_mod: Optional ``subprocess`` module override for tests.
        telemetry_out: Optional dict populated in-place with call telemetry.
        effort: Optional reasoning effort hint exported via ``EVAL_MODEL_EFFORT``.
        role: Optional role hint (``candidate``/``grader``) exported via ``EVAL_MODEL_ROLE``.

    Returns:
        Parsed JSON object emitted by the command on stdout.

    Raises:
        RuntimeError: If the command exits non-zero.
    """
    env = dict(os.environ)
    env["EVAL_SCHEMA_JSON"] = json.dumps(schema)
    if effort:
        env["EVAL_MODEL_EFFORT"] = effort
    if role:
        env["EVAL_MODEL_ROLE"] = role
        env["EVAL_MODEL_TIER"] = "pro" if role == "grader" else "default"
    t0 = time.perf_counter()
    completed = subprocess_mod.run(
        cmd,
        cwd=cwd,
        shell=True,
        input=prompt,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Backend command exited with code {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    parsed = extract_json_object(completed.stdout)
    embedded = parsed.pop("_telemetry", None)
    raw_tele: dict[str, Any] = dict(embedded) if isinstance(embedded, dict) else {}
    raw_tele.setdefault("duration_ms", elapsed_ms)
    _record_telemetry(telemetry_out, raw_tele)
    return parsed


def run_openai_backend(
    prompt: str,
    schema: dict[str, Any],
    *,
    model: str,
    telemetry_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call an OpenAI-compatible Chat Completions endpoint for JSON output.

    Args:
        prompt: User prompt text.
        schema: JSON Schema enforced via ``response_format``.
        model: Model name (for example ``gpt-4o-mini``).
        telemetry_out: Optional dict populated in-place with usage and duration.

    Returns:
        Parsed JSON object from the first completion choice.

    Raises:
        RuntimeError: If ``OPENAI_API_KEY`` is unset or the API fails.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for --backend openai")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip(
        "/"
    )
    t0 = time.perf_counter()
    response = _post_json(
        f"{base_url}/chat/completions",
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "agent_eval",
                    "strict": True,
                    "schema": schema,
                },
            },
        },
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    raw_usage = response.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    raw_details = usage.get("prompt_tokens_details")
    prompt_details: dict[str, Any] = (
        raw_details if isinstance(raw_details, dict) else {}
    )
    raw_tele: dict[str, Any] = {
        "turns": 1,
        "tool_calls": 0,
        "duration_ms": elapsed_ms,
    }
    if usage.get("prompt_tokens") is not None:
        raw_tele["input_tokens"] = usage["prompt_tokens"]
    if usage.get("completion_tokens") is not None:
        raw_tele["output_tokens"] = usage["completion_tokens"]
    if prompt_details.get("cached_tokens") is not None:
        raw_tele["cached_tokens"] = prompt_details["cached_tokens"]
    _record_telemetry(telemetry_out, raw_tele)
    content = response["choices"][0]["message"]["content"]
    return extract_json_object(content)


def run_anthropic_backend(
    prompt: str,
    schema: dict[str, Any],
    *,
    model: str,
    telemetry_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call the Anthropic Messages API requesting structured JSON output.

    Args:
        prompt: User prompt text.
        schema: JSON Schema included in the prompt instruction.
        model: Claude model identifier.
        telemetry_out: Optional dict populated in-place with usage and duration.

    Returns:
        Parsed JSON object from the assistant text response.

    Raises:
        RuntimeError: If ``ANTHROPIC_API_KEY`` is unset or the API fails.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required for --backend anthropic")
    full_prompt = (
        f"{prompt}\n\nOutput ONLY raw JSON conforming to schema:\n{json.dumps(schema)}"
    )
    t0 = time.perf_counter()
    response = _post_json(
        "https://api.anthropic.com/v1/messages",
        {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        {
            "model": model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": full_prompt}],
        },
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    raw_usage = response.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    raw_tele: dict[str, Any] = {
        "turns": 1,
        "tool_calls": 0,
        "duration_ms": elapsed_ms,
    }
    if any(
        usage.get(k) is not None
        for k in (
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
    ):
        raw_tele["input_tokens"] = (
            int(usage.get("input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0)
            + int(usage.get("cache_creation_input_tokens") or 0)
        )
    if usage.get("cache_read_input_tokens") is not None:
        raw_tele["cached_tokens"] = usage["cache_read_input_tokens"]
    if usage.get("output_tokens") is not None:
        raw_tele["output_tokens"] = usage["output_tokens"]
    _record_telemetry(telemetry_out, raw_tele)
    blocks = response.get("content", [])
    text = "".join(block.get("text", "") for block in blocks if isinstance(block, dict))
    return extract_json_object(text)


def run_gemini_backend(
    prompt: str,
    schema: dict[str, Any],
    *,
    model: str,
    telemetry_out: dict[str, Any] | None = None,
    effort: str = "",
) -> dict[str, Any]:
    """Call the Gemini ``generateContent`` REST API requesting JSON output.

    Args:
        prompt: User prompt text.
        schema: JSON Schema passed in ``generationConfig.responseJsonSchema``.
        model: Gemini model identifier (for example ``gemini-2.5-flash``).
        telemetry_out: Optional dict populated in-place with usage and duration.
        effort: Optional thinking effort level (``"low"``, ``"medium"``, ``"high"``).

    Returns:
        Parsed JSON object from the first candidate text part.

    Raises:
        RuntimeError: If ``GEMINI_API_KEY`` is unset or the API fails.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for --backend gemini")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    gen_config: dict[str, Any] = {
        "responseMimeType": "application/json",
        "responseJsonSchema": schema,
    }
    if effort.strip():
        gen_config["thinkingConfig"] = {"thinkingLevel": effort.strip().upper()}
    t0 = time.perf_counter()
    response = _post_json(
        url,
        {"Content-Type": "application/json"},
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        },
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    raw_usage = response.get("usageMetadata")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    raw_tele: dict[str, Any] = {
        "turns": 1,
        "tool_calls": 0,
        "duration_ms": elapsed_ms,
    }
    if usage.get("promptTokenCount") is not None:
        raw_tele["input_tokens"] = usage["promptTokenCount"]
    if usage.get("cachedContentTokenCount") is not None:
        raw_tele["cached_tokens"] = usage["cachedContentTokenCount"]
    if (
        usage.get("candidatesTokenCount") is not None
        or usage.get("thoughtsTokenCount") is not None
    ):
        raw_tele["output_tokens"] = int(usage.get("candidatesTokenCount") or 0) + int(
            usage.get("thoughtsTokenCount") or 0
        )
    _record_telemetry(telemetry_out, raw_tele)
    parts = response["candidates"][0]["content"]["parts"]
    text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
    return extract_json_object(text)


def _default_model_for_backend(backend: str) -> str:
    """Return a sensible default candidate model name when ``--model`` is omitted.

    Args:
        backend: Selected backend identifier.

    Returns:
        Default candidate model string for the backend.
    """
    defaults = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-sonnet-latest",
        "gemini": "gemini-2.5-flash",
        "cmd": "default",
        "dump": "dump",
    }
    return defaults.get(backend, "default")


def _default_grader_model_for_backend(backend: str, fallback_model: str) -> str:
    """Return a Pro-tier default rubric grader model from ``configs/agent_eval.json``.

    Args:
        backend: Selected backend identifier.
        fallback_model: Candidate model fallback for non-API backends.

    Returns:
        Default grader model string for the backend.
    """
    cfg = agent_eval_telemetry.load_eval_config()
    defaults = cfg.get("grader", {}).get("backend_defaults", {})
    if isinstance(defaults, dict) and backend in defaults:
        return str(defaults[backend])
    return fallback_model
