"""Stdlib-only PreToolUse guardrails for swarm and subagent model selection.

Enforces StepCOVNet's Gemini Neon + Gemini Helium swarm model policy:
- Permanently bans Gemini Carbon and third-party (non-Gemini) models.
- Requires explicit ``model`` on every ``swarm(action="add")`` so workers never
  silently inherit ``@coordinator``'s Neon model.
- Keeps stateless watchers and hardware launchers (``monitor*``, ``perf-watch*``,
  ``lane*``) and ``name="all"`` switches strictly locked off Neon.
- Forbids ``neon-xhigh`` on non-coordinator swarm workers.
- Requires an explicit ``Neon need: <reason>`` justification in ``brief`` (or
  every task entry when ``tasks`` is used without ``brief``) when spawning a
  Neon swarm worker.
- Requires ``git reset --hard`` + ``git clean -fd`` (or equivalent ``-df`` /
  ``-f -d``) on ``workspace="share"`` spawns that reference git checkout/switch,
  ``origin/master``, or remote/training launch commands so inherited dirty files
  cannot silently leave Colab/training on stale code.
"""

from __future__ import annotations

import re
from typing import Any

_EFFORTS = frozenset({"low", "medium", "high", "xhigh"})
_NEON_ID_RE = re.compile(
    r"^(?:gemini-(?:4-)?)?neon-(low|medium|high|xhigh)$",
    re.IGNORECASE,
)
_HELIUM_ID_RE = re.compile(
    r"^(?:gemini-(?:4-)?)?helium-(?:tiered-)?(low|medium|high|xhigh)$",
    re.IGNORECASE,
)
_NEON_DISPLAY_RE = re.compile(
    r"^gemini\s+(?:4\s+)?neon\s*\(\s*(low|medium|high|xhigh)\s*\)$",
    re.IGNORECASE,
)
_HELIUM_DISPLAY_RE = re.compile(
    r"^gemini\s+(?:4\s+)?helium\s*\(\s*(low|medium|high|xhigh)\s*\)$",
    re.IGNORECASE,
)
_HYDROGEN_ALLOWED_RE = re.compile(
    r"^(?:(?:gemini-(?:4-)?)?hydrogen-(?:tiered-)?(low|medium|high|xhigh)"
    r"|gemini\s+(?:4\s+)?hydrogen\s*\(\s*(low|medium|high|xhigh)\s*\))$",
    re.IGNORECASE,
)
_SUBAGENT_BUILTIN_ALIASES = frozenset(
    {
        "inherit",
        "flash_lite",
        "flash",
        "pro",
        "orchestrator (neon)",
        "gemini-pro-orchestrator-neon",
    }
)
_CARBON_RE = re.compile(r"\bcarbon\b", re.IGNORECASE)
_THIRD_PARTY_RE = re.compile(
    r"\b(?:claude|sonnet|opus|haiku|anthropic|openai|gpt|chatgpt|deepseek|llama|mistral|qwen|grok)\b",
    re.IGNORECASE,
)
_NEON_NEED_RE = re.compile(
    r"\bneon\s+need[*_`]*\s*:\s*[*_`]*\s*[A-Za-z0-9]",
    re.IGNORECASE,
)
_SHARE_GIT_OR_LAUNCH_RE = re.compile(
    r"\bgit\s+(?:checkout|switch)\b|\borigin/master\b|colab_run_remote\.sh|\bscripts/train_",
    re.IGNORECASE,
)
_SHARE_CLEAN_RESET_RE = re.compile(
    r"\bgit\s+reset\s+--hard\b",
    re.IGNORECASE,
)
_SHARE_GIT_CLEAN_RE = re.compile(
    r"\bgit\s+clean\s+(?:-[a-zA-Z]*(?:f[a-zA-Z]*d|d[a-zA-Z]*f)[a-zA-Z]*|-f\s+-d|-d\s+-f)\b",
    re.IGNORECASE,
)
_HELIUM_LOCKED_EXACT = frozenset({"monitor", "perf-watch", "perf_watch", "lane"})
_HELIUM_LOCKED_PREFIXES = (
    "monitor-",
    "monitor_",
    "perf-watch-",
    "perf-watch_",
    "perf_watch-",
    "perf_watch_",
    "lane-",
    "lane_",
)


def classify_swarm_model(model: str) -> tuple[str, str]:
    """Classify a swarm model identifier or display name into ``(family, effort)``.

    Args:
        model: Raw ``model`` argument passed to ``swarm``.

    Returns:
        ``(family, effort)`` where ``family`` is one of ``"neon"``,
        ``"helium"``, ``"carbon"``, ``"third_party"``, ``"empty"``, or
        ``"other"``, and ``effort`` is ``"low"|"medium"|"high"|"xhigh"|""``.
    """
    cleaned = model.strip()
    if not cleaned:
        return ("empty", "")
    if _CARBON_RE.search(cleaned):
        return ("carbon", "")
    if _THIRD_PARTY_RE.search(cleaned):
        return ("third_party", "")
    for pat, fam in (
        (_NEON_ID_RE, "neon"),
        (_NEON_DISPLAY_RE, "neon"),
        (_HELIUM_ID_RE, "helium"),
        (_HELIUM_DISPLAY_RE, "helium"),
    ):
        m = pat.match(cleaned)
        if m:
            effort = (m.group(1) or "").lower()
            return (fam, effort if effort in _EFFORTS else "")
    return ("other", "")


def is_helium_locked_role(name: str) -> bool:
    """Return True if ``name`` is a watcher or launcher role locked off Neon."""
    low = name.strip().lower()
    return low in _HELIUM_LOCKED_EXACT or low.startswith(_HELIUM_LOCKED_PREFIXES)


def _extract_task_texts(tasks: Any) -> list[str]:
    """Return non-empty task strings from a ``swarm(action='add')`` ``tasks`` arg."""
    if not isinstance(tasks, list):
        return []
    texts: list[str] = []
    for item in tasks:
        if isinstance(item, dict):
            text = str(item.get("brief") or item.get("task") or "").strip()
        else:
            text = str(item or "").strip()
        if text:
            texts.append(text)
    return texts


def _has_neon_need_justification(brief: str, tasks: Any) -> bool:
    """Return True when ``brief`` (or every non-empty ``tasks`` entry) states ``Neon need:``."""
    if _NEON_NEED_RE.search(brief):
        return True
    if brief.strip():
        return False
    texts = _extract_task_texts(tasks)
    return bool(texts) and all(_NEON_NEED_RE.search(t) for t in texts)


def _deny(reason: str) -> dict[str, Any]:
    return {"decision": "deny", "reason": reason}


def _check_share_workspace_clean_reset(
    name: str,
    fork: str,
    workspace: str,
    brief: str,
    tasks: Any,
) -> dict[str, Any] | None:
    """Block ``workspace='share'`` briefs that risk stale dirty-worktree code."""
    if workspace != "share":
        return None
    brief_clean = brief.strip()
    task_texts = _extract_task_texts(tasks)
    if task_texts:
        units = [f"{brief_clean}\n{t}" if brief_clean else t for t in task_texts]
    elif brief_clean:
        units = [brief_clean]
    else:
        return None
    for unit in units:
        if not _SHARE_GIT_OR_LAUNCH_RE.search(unit):
            continue
        if not (
            _SHARE_CLEAN_RESET_RE.search(unit) and _SHARE_GIT_CLEAN_RE.search(unit)
        ):
            target = name or fork or "worker"
            return _deny(
                f'[RSI-HOOK:SWARM-SHARE-CLEAN-RESET] `workspace="share"` worker `{target}` '
                "inherits uncommitted dirty edits from the parent checkout, so bare "
                "`git checkout -B ... origin/master` silently leaves stale code on disk. "
                "Include `git fetch origin master && git reset --hard origin/master && "
                "git clean -fd && git checkout -B <branch> origin/master` as Line 1 of `brief`."
            )
    return None


def check_swarm_tool_use(args: dict[str, Any]) -> dict[str, Any]:
    """Validate ``swarm`` PreToolUse arguments against the Neon/Helium policy.

    Args:
        args: ``toolCall.args`` dictionary from the PreToolUse payload.

    Returns:
        Hook decision dict (``{"decision": "allow"}`` or
        ``{"decision": "deny", "reason": ...}``).
    """
    action = str(args.get("action") or "").strip().lower()
    if action not in {"add", "model"}:
        return {"decision": "allow"}

    model = str(args.get("model") or "").strip()
    name = str(args.get("name") or "").strip()
    fork = str(args.get("fork") or "").strip()
    brief = str(args.get("brief") or "")
    tasks = args.get("tasks")

    if not model:
        return _deny(
            f"[RSI-HOOK:SWARM-MODEL-REQUIRED] Pass an explicit `model` on "
            f'`swarm(action="{action}")` (e.g. `gemini-helium-low|medium|high` '
            "or `gemini-4-neon-medium|high`) — omitting `model` silently "
            "inherits `@coordinator`'s Neon model onto workers."
        )

    family, effort = classify_swarm_model(model)
    if family == "carbon":
        return _deny(
            f"[RSI-HOOK:SWARM-NO-CARBON] Model `{model}` is banned: Gemini "
            "Carbon is permanently disallowed. Use Gemini Neon (Pro) or "
            "Gemini Helium (non-Pro) only."
        )
    if family == "third_party":
        return _deny(
            f"[RSI-HOOK:SWARM-NO-THIRD-PARTY] Model `{model}` is banned: "
            "third-party models are permanently disallowed. Use Gemini Neon "
            "(Pro) or Gemini Helium (non-Pro) only."
        )
    if family not in {"neon", "helium"}:
        return _deny(
            f"[RSI-HOOK:SWARM-MODEL-BANNED] Model `{model}` is not an allowed "
            "swarm tier. Use `gemini-helium-{low,medium,high}` (default) or "
            "`gemini-4-neon-{medium,high}` (qualified surgical Neon workers; "
            "`gemini-4-neon-{high,xhigh}` for `coordinator` only)."
        )

    is_coordinator = action == "model" and (not name or name.lower() == "coordinator")
    if is_coordinator:
        return {"decision": "allow"}

    if family == "neon":
        if action == "model" and name.lower() == "all":
            return _deny(
                '[RSI-HOOK:SWARM-NEON-LOCKED-ROLE] Cannot switch `name="all"` '
                "onto Neon — `monitor*`, `perf-watch*`, and `lane*` must stay "
                "locked on Helium (`gemini-helium-low`)."
            )
        locked_target = (
            name
            if is_helium_locked_role(name)
            else (fork if is_helium_locked_role(fork) else "")
        )
        if locked_target:
            return _deny(
                f"[RSI-HOOK:SWARM-NEON-LOCKED-ROLE] Worker `{locked_target}` is a "
                "watcher/launcher role locked on `gemini-helium-low` — never "
                "assign Neon to `monitor*`, `perf-watch*`, or `lane*`."
            )
        if effort == "xhigh":
            return _deny(
                f"[RSI-HOOK:SWARM-WORKER-NO-XHIGH] `{model}` is reserved for "
                "`coordinator` only — swarm workers may use at most "
                "`gemini-4-neon-medium` or `gemini-4-neon-high`."
            )
        if action == "add" and not _has_neon_need_justification(brief, tasks):
            return _deny(
                f"[RSI-HOOK:SWARM-NEON-NEED-REQUIRED] Spawning Neon worker "
                f"`{name or fork}` requires an explicit 1-line `Neon need: <reason>` "
                "justification and single-deliverable down-tier/kill exit "
                "condition in `brief` (or every `tasks` entry)."
            )

    if action == "add":
        share_denial = _check_share_workspace_clean_reset(
            name=name,
            fork=fork,
            workspace=str(args.get("workspace") or "").strip().lower(),
            brief=brief,
            tasks=tasks,
        )
        if share_denial is not None:
            return share_denial

    return {"decision": "allow"}


def check_subagent_tool_use(args: dict[str, Any]) -> dict[str, Any]:
    """Validate ``invoke_subagent`` PreToolUse arguments against Carbon/third-party bans.

    Args:
        args: ``toolCall.args`` dictionary from the PreToolUse payload.

    Returns:
        Hook decision dict (``{"decision": "allow"}`` or
        ``{"decision": "deny", "reason": ...}``).
    """
    model = str(args.get("Model") or args.get("model") or "").strip()
    if not model:
        return {"decision": "allow"}
    if model.lower() in _SUBAGENT_BUILTIN_ALIASES:
        return {"decision": "allow"}
    family, _ = classify_swarm_model(model)
    if family in {"neon", "helium"} or _HYDROGEN_ALLOWED_RE.match(model):
        return {"decision": "allow"}
    if family == "carbon":
        return _deny(
            f"[RSI-HOOK:SUBAGENT-NO-CARBON] Subagent model `{model}` is "
            "banned: Gemini Carbon is permanently disallowed. Use Gemini Neon "
            "or Gemini Helium / `pro` / `flash` / `inherit` instead."
        )
    if family == "third_party":
        return _deny(
            f"[RSI-HOOK:SUBAGENT-NO-THIRD-PARTY] Subagent model `{model}` is "
            "banned: third-party models are permanently disallowed."
        )
    return _deny(
        f"[RSI-HOOK:SUBAGENT-MODEL-BANNED] Subagent model `{model}` is not "
        "in the allowed Gemini Neon/Helium/tier-alias set (zero Carbon, zero "
        "third-party)."
    )
