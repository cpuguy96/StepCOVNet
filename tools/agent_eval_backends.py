"""API and CLI backend callers for ``scripts/run_agent_eval.py``."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import urllib.error
import urllib.request
from typing import Any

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


def run_cmd_backend(
    prompt: str,
    schema: dict[str, Any],
    cmd: str,
    *,
    cwd: pathlib.Path,
    subprocess_mod: Any = subprocess,
) -> dict[str, Any]:
    """Invoke a shell/CLI backend passing ``prompt`` on stdin and schema in env.

    Args:
        prompt: Prompt text sent to the subprocess stdin.
        schema: JSON Schema passed to the subprocess in ``EVAL_SCHEMA_JSON``.
        cmd: Shell command template or CLI executable invoked via ``subprocess.run``.
        cwd: Working directory for the command.

    Returns:
        Parsed JSON object emitted by the command on stdout.

    Raises:
        RuntimeError: If the command exits non-zero.
    """
    env = dict(os.environ)
    env["EVAL_SCHEMA_JSON"] = json.dumps(schema)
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
    if completed.returncode != 0:
        raise RuntimeError(
            f"Backend command exited with code {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    return extract_json_object(completed.stdout)


def run_openai_backend(
    prompt: str,
    schema: dict[str, Any],
    *,
    model: str,
) -> dict[str, Any]:
    """Call an OpenAI-compatible Chat Completions endpoint for JSON output.

    Args:
        prompt: User prompt text.
        schema: JSON Schema enforced via ``response_format``.
        model: Model name (for example ``gpt-4o-mini``).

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
    content = response["choices"][0]["message"]["content"]
    return extract_json_object(content)


def run_anthropic_backend(
    prompt: str,
    schema: dict[str, Any],
    *,
    model: str,
) -> dict[str, Any]:
    """Call the Anthropic Messages API requesting structured JSON output.

    Args:
        prompt: User prompt text.
        schema: JSON Schema included in the prompt instruction.
        model: Claude model identifier.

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
    blocks = response.get("content", [])
    text = "".join(block.get("text", "") for block in blocks if isinstance(block, dict))
    return extract_json_object(text)


def run_gemini_backend(
    prompt: str,
    schema: dict[str, Any],
    *,
    model: str,
) -> dict[str, Any]:
    """Call the Gemini ``generateContent`` REST API requesting JSON output.

    Args:
        prompt: User prompt text.
        schema: JSON Schema passed in ``generationConfig.responseJsonSchema``.
        model: Gemini model identifier (for example ``gemini-2.5-flash``).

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
    response = _post_json(
        url,
        {"Content-Type": "application/json"},
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            },
        },
    )
    parts = response["candidates"][0]["content"]["parts"]
    text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
    return extract_json_object(text)


def _default_model_for_backend(backend: str) -> str:
    """Return a sensible default model name when ``--model`` is omitted.

    Args:
        backend: Selected backend identifier.

    Returns:
        Default model string for the backend.
    """
    defaults = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-sonnet-latest",
        "gemini": "gemini-2.5-flash",
        "cmd": "default",
        "dump": "dump",
    }
    return defaults.get(backend, "default")
