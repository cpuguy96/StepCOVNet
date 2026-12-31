"""Cross-session proactive RSI lifecycle hooks (PreToolUse, PreInvocation, Stop).

Reads protojson camelCase hook payloads from ``stdin`` and prints strict
protojson results to ``stdout`` using Python 3.10+ stdlib only (<15 ms).
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

from tools.agent import rsi_burn_policy, rsi_hang_guard, rsi_swarm_guard
from tools.agent import rsi_hook_helpers as _h
from tools.ci import audit_commit_msg

# Re-exported for compatibility with tests and downstream threshold checks.
_DATA_STALL_MAX_RATIO = _h.DATA_STALL_MAX_RATIO
_LOW_GPU_UTIL_THRESHOLD_PCT = _h.LOW_GPU_UTIL_THRESHOLD_PCT
detect_anomalies_in_text = _h.detect_anomalies_in_text

_TEE_PIPE_RE = re.compile(r"\|\s*tee(?:\s+|$)")
_PIPEFAIL_RE = re.compile(
    r"\bset\s+-[a-zA-Z]*o\s+pipefail\b|\bset\s+-[a-zA-Z]*e[a-zA-Z]*u[a-zA-Z]*o\s+pipefail\b"
)
_POWERSHELL_RE = re.compile(r"\bTee-Object\b|\$LASTEXITCODE\b")
_COLAB_EXEC_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:(?:[A-Z_][A-Z0-9_]*=\S+\s+)*)"
    r"(?:\S+/)?colab\b[^\n;|&]*\bexec\b"
)
_OS_TIMEOUT_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:(?:[A-Z_][A-Z0-9_]*=\S+\s+)*)timeout\b"
)
_WATCHER_EXITED_LOG_RE = re.compile(
    r"\[watch-run-perf\]\s+ANOMALY\s+\([^)]+\)\s+in\s+(\S+?):"
)
_BG_TASK_LOG_RE = re.compile(r"Task logs are available at:\s*file://(\S+)")
_LONG_TRAIN_CMD_HINTS = (
    "colab_run_remote.sh",
    "train_itgpt_placement.py",
    "train_selection.py",
    "train_ddcl_placement.py",
    "train_ddc_placement.py",
    "train_kind_planner.py",
)
_ASK_INSTEAD_OF_ACT_RE = re.compile(
    r"(?:\b(?:want me to|would you like me to|should i|do you want me to)\s+"
    r"(?:fix|patch|run|resume|restart|implement|add|update|clean|stop|kill|audit|"
    r"check|investigate|optimize|profile|apply|regenerate|switch|change|remove|"
    r"replace|scrub|simplify|consolidate|rename|move|edit|revise|"
    r"monitor|watch|track|poll|verify)\b"
    r"|\b(?:tell me|let me know)\s+which\b[^\n]{0,60}\b(?:want|applied|apply|run|do)\b"
    r"|\bsay\s+['\"*]*do\s+(?:it|them|all|\d)[^\n]{0,40})",
    re.IGNORECASE,
)
_DEFER_INSTEAD_OF_ACT_RE = re.compile(
    r"\b(?:for future runs|worth (?:optimizing|fixing) later|in a follow[- ]up|"
    r"next refactor|biggest remaining [^\n]{0,40} win|left on the table)\b",
    re.IGNORECASE,
)
_SELF_DEFERRAL_VERBS = (
    r"(?:fix|patch|clean(?:\s+up)?|update|correct|remove|scrub|revise|edit|refactor|"
    r"simplify|rename|add|implement|wire|run|verify|audit|check|sync|regenerate)"
)
_SELF_DEFERRAL_MODALS = r"(?:should|need\s+to|ought\s+to|must)"
_SELF_DEFERRAL_RE = re.compile(
    rf"(?:\b(?:i|we)\s+(?:also|still)\s+{_SELF_DEFERRAL_MODALS}\s+{_SELF_DEFERRAL_VERBS}\b"
    rf"|\b(?:i|we)\s+{_SELF_DEFERRAL_MODALS}\s+(?:also|still)\s+{_SELF_DEFERRAL_VERBS}\b"
    rf"|\bi\s+{_SELF_DEFERRAL_MODALS}\s+{_SELF_DEFERRAL_VERBS}\b"
    rf"|\b(?:i(?:'ll|\s+will|'m\s+going\s+to)|we(?:'ll|\s+will|'re\s+going\s+to))\s+"
    rf"(?:also\s+|still\s+)?{_SELF_DEFERRAL_VERBS}\b"
    r"(?:[^\n.!?]|\.(?!\s+(?-i:[A-Z])|\s*$)){0,120}"
    r"\b(?:later|next(?:\s+(?:commit|turn|pr|wave|pass))?|"
    r"in\s+(?:a|the)\s+(?:follow[- ]up|separate\s+(?:pr|commit|pass|turn))|"
    r"after\s+this|soon)\b)",
    re.IGNORECASE,
)
_QUOTED_EXAMPLE_SPAN_RE = re.compile(
    r'"[^"\n]*"|(?<!\w)\'(?:[^\'\n]|(?<=\w)\'(?=\w))+\'(?!\w)'
)
_SELF_DEFERRAL_CLAUSE_SEP_RE = re.compile(
    r"[;—–]|,\s*(?:and|so|but)\b",
    re.IGNORECASE,
)
_SELF_DEFERRAL_COND_PREFIX_RE = re.compile(
    r"(?:^\s*(?:if|when|whenever|once|unless|before|after)\b"
    r"|\b(?:recommended|thought|noted|assumed|flagged|asked)\s+(?:that\s+|whether\s+)?$)",
    re.IGNORECASE,
)
_SELF_DEFERRAL_CHOICE_RE = re.compile(
    r"\b(?:choose\s+between|backwards?\s+compat(?:ibility|ible)?|"
    r"or\s+(?:use|keep|impute|leave|prefer|stay))\b",
    re.IGNORECASE,
)
_DESTRUCTIVE_CONSEQUENCE_RE = re.compile(
    r"\b(?:that|this|it|doing\s+so)\s+(?:will|would|could)\b"
    r"(?:[^\n.!?]|\.(?!\s|$))*"
    r"\b(?:overwrite|delete|force[- ]push|reset\s+--hard|rm\s+-rf|drop\s+table)\b",
    re.IGNORECASE,
)
_FILE_REF_SUFFIX_RE = r"(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)?"
_UNFIXED_BUG_REPORT_RE = re.compile(
    r"(?:\b(?:concrete|mechanical|isolated|proven)\s+(?:mechanical\s+|code\s+)?bug(?!\s+fix\b)"
    rf"(?:\s+in\s+\S+\.(?:py|sh){_FILE_REF_SUFFIX_RE})?\b"
    r"|\b0\s*CU\s+fix\b"
    r"|\brouting\s+updated\s+to\b[^\n]{0,80}\b(?:fix|lock|patch)\b"
    rf"|\b(?:found|isolated|caught)\s+(?:a\s+|an\s+|the\s+)?(?:concrete\s+|mechanical\s+)?(?:bug|defect)\s+in\s+\S+\.(?:py|sh){_FILE_REF_SUFFIX_RE})",
    re.IGNORECASE,
)
_BUG_CLAUSE_SPLIT_RE = re.compile(r"\.(?=\s|$)|[;!?—–]| - ")
_BUG_SENTENCE_SPLIT_RE = re.compile(r"\.(?=\s|$)|[;!—–]| - ")
_PAST_FIX_VERBS = (
    r"(?:fixed|resolved|shipped|landed|merged|closed|patched|eliminated|reverted|"
    r"committed|pushed|verified|applied|cherry[- ]picked)"
)
_NEGATED_ACTION_BEFORE_RE = re.compile(
    rf"(?:\bnot|n['’]t|\bnever|\byet\s+to)\s+(?:\w+\s+){{0,2}}{_PAST_FIX_VERBS}\b",
    re.IGNORECASE,
)
_BUG_PREFIX_EXEMPT_RE = re.compile(
    r"(?:\b(?:no|zero|never|without)\s+(?:(?:a|an|the|any|such|other|remaining|new|single)\s+){0,2}$"
    r"|\b(?:no|zero)\s+evidence\s+of\s+(?:(?:a|an|the|any)\s+)?$"
    r"|\bnot\s+(?:(?:a|an|the|any|single)\s+){1,2}$"
    r"|\b(?:is|was|are|were)\s+not\s+(?:(?:a|an|the|any|single)\s+){0,2}$"
    r"|\b(?:isn|wasn|aren|weren)['’]t\s+(?:(?:a|an|the|any|single)\s+){0,2}$"
    r"|\bpreviously\s+$"
    r"|(?:\bnot|n['’]t)\s+(?:have|find|contain|see|hit|trigger|introduce|leave|report|reproduce)\s+(?:(?:a|an|the|any|that|this|single)\s+){0,2}$"
    rf"|\b(?:already\s+|previously\s+)?{_PAST_FIX_VERBS}"
    r"(?::\s*|\s+(?:(?:a|an|the|that|this)\s+){0,2})$)",
    re.IGNORECASE,
)
_BUG_SUFFIX_EXEMPT_RE = re.compile(
    r"(?:^\s*(?:(?:is|was|has\s+been)\s+(?:already\s+)?(?:fixed|resolved|landed|merged|shipped|patched|closed|on\s+(?:main|master))"
    r"|[:(,]\s*already\s+(?:fixed|resolved|landed|merged|shipped|patched|closed)"
    r"|already\s+(?:fixed|resolved|landed|merged|shipped|patched|closed))\b"
    r"|^\s+(?:and|then)\s+(?:fixed|resolved|landed|merged|shipped|patched)\s+(?:it|the\s+fix|this)\b(?!\s+for\b))",
    re.IGNORECASE,
)
_FENCED_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_SINGLE_FILE_TOKEN_RE = re.compile(
    r"^([^\s`:]+\.(?:py|sh|json|ya?ml|toml))(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)?$",
    re.I,
)


def _strip_code_preserving_filenames(text: str) -> str:
    """Strip fenced/inline code while unwrapping single-token filename backticks."""
    no_fences = _FENCED_CODE_BLOCK_RE.sub("", text)
    return _INLINE_CODE_SPAN_RE.sub(
        lambda m: (
            fm.group(1) if (fm := _SINGLE_FILE_TOKEN_RE.match(m.group(1))) else ""
        ),
        no_fences,
    )


def _has_unfixed_bug_report(final_reply: str) -> bool:
    """Return True if prose reports a concrete unfixed bug/0-CU fix outside negations."""
    cleaned = _strip_code_preserving_filenames(final_reply)
    for line in cleaned.splitlines():
        for match in _UNFIXED_BUG_REPORT_RE.finditer(line):
            raw_prefix = line[max(0, match.start() - 64) : match.start()]
            prefix = _BUG_CLAUSE_SPLIT_RE.split(raw_prefix)[-1]
            raw_suffix = line[match.end() : min(len(line), match.end() + 64)]
            sentence_tail = _BUG_SENTENCE_SPLIT_RE.split(raw_suffix)[0]
            suffix = _BUG_CLAUSE_SPLIT_RE.split(raw_suffix)[0]
            if (
                "?" not in sentence_tail
                and not _NEGATED_ACTION_BEFORE_RE.search(prefix)
                and (
                    _BUG_PREFIX_EXEMPT_RE.search(prefix)
                    or _BUG_SUFFIX_EXEMPT_RE.search(suffix)
                )
            ):
                continue
            return True
    return False


_DESTRUCTIVE_ONLY_RE = re.compile(
    r"\b(?:force[- ]push|reset\s+--hard|delete|drop\s+table|rm\s+-rf|choose\s+between)\b",
    re.IGNORECASE,
)
_ASK_CHOICE_OR_DESTRUCTIVE_RE = re.compile(
    r"\b(?:force[- ]push|reset\s+--hard|delete|drop\s+table|rm\s+-rf|choose\s+between|"
    r"overwrite|backwards?\s+compat(?:ibility|ible)?|"
    r"or\s+(?:use|keep|impute|leave|prefer|stay)\b)",
    re.IGNORECASE,
)
_FOLLOWUP_DESTRUCTIVE_SENTENCE_RE = re.compile(
    r"^\s*(?:that|this|it|doing\s+so)\s+(?:will|would|could)\b"
    r"(?:[^\n.!?]|\.(?!\s|$))*"
    r"\b(?:overwrite|delete|force[- ]push|reset\s+--hard|rm\s+-rf|drop\s+table)\b",
    re.IGNORECASE,
)


def _sentence_bounds(text: str, start: int, end: int) -> tuple[int, int, int]:
    """Return ``(sent_start, sent_end, para_end)`` around ``[start, end)``."""
    para_start = text.rfind("\n", 0, start) + 1
    sent_start = para_start
    for sep in re.finditer(
        r"(?:(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)\.|[!?])+(?:\s+|$)",
        text[para_start:start],
    ):
        sent_start = para_start + sep.end()
    para_end = text.find("\n", end)
    if para_end == -1:
        para_end = len(text)
    tail = text[end:para_end]
    end_sep = re.search(r"[!?]+|(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)\.(?=\s|$)", tail)
    sent_end = end + (end_sep.end() if end_sep else len(tail))
    return sent_start, sent_end, para_end


def _sentence_and_followup(text: str, start: int, end: int) -> tuple[str, str]:
    """Return ``(containing_sentence, same_paragraph_followup)`` around a match."""
    sent_start, sent_end, para_end = _sentence_bounds(text, start, end)
    return text[sent_start:sent_end], text[sent_end:para_end]


def _has_unexempt_ask_instead_of_act(prose_reply: str) -> bool:
    """Return True when ``prose_reply`` asks permission to act without a local choice/destructive risk.

    Choice/destructive exemptions are scoped to the sentence containing the
    matched permission question (plus an immediately following same-paragraph
    consequence sentence naming a destructive risk), so unrelated earlier prose
    like ``"or use"`` or ``"never overwrite"`` cannot silence ``ACT-DONT-ASK``.
    """
    for match in _ASK_INSTEAD_OF_ACT_RE.finditer(prose_reply):
        question_sentence, followup = _sentence_and_followup(
            prose_reply, match.start(), match.end()
        )
        if _ASK_CHOICE_OR_DESTRUCTIVE_RE.search(question_sentence):
            continue
        if _FOLLOWUP_DESTRUCTIVE_SENTENCE_RE.search(followup):
            continue
        return True
    return False


def _has_unexempt_self_deferral(prose_reply: str) -> bool:
    """Return True when ``prose_reply`` states an unexecuted first-person action deferral.

    Strips fenced code blocks and quoted meta-examples so discussions of hook
    patterns never self-trigger, while catching declarative deferrals like
    ``"I should also clean up ..."`` unless the local clause is a leading
    conditional/past-speech frame, poses a trade-off choice, or cites a
    destructive confirmation/consequence.
    """
    cleaned = _QUOTED_EXAMPLE_SPAN_RE.sub(
        "", _FENCED_CODE_BLOCK_RE.sub("", prose_reply)
    )
    for match in _SELF_DEFERRAL_RE.finditer(cleaned):
        sent_start, sent_end, para_end = _sentence_bounds(
            cleaned, match.start(), match.end()
        )
        prefix = cleaned[sent_start : match.start()]
        clause_prefix = _SELF_DEFERRAL_CLAUSE_SEP_RE.split(prefix)[-1]
        sentence = cleaned[sent_start:sent_end]
        tail_and_followup = cleaned[match.end() : para_end]
        if _SELF_DEFERRAL_COND_PREFIX_RE.search(clause_prefix):
            continue
        if _SELF_DEFERRAL_CHOICE_RE.search(sentence):
            continue
        if (
            "?" in sentence and _ASK_CHOICE_OR_DESTRUCTIVE_RE.search(sentence)
        ) or _DESTRUCTIVE_CONSEQUENCE_RE.search(tail_and_followup):
            continue
        return True
    return False


_PASSIVE_TOOLS = rsi_burn_policy.PASSIVE_TOOLS


def handle_pre_tool_use(payload: dict[str, Any]) -> dict[str, Any]:
    """Enforce swarm/subagent model bans, blind-audit before ``git push``, ``pipefail`` on ``| tee``, and ``timeout`` on ``colab exec``."""
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict):
        return {"decision": "allow"}
    tool_name = str(tool_call.get("name", ""))
    args = tool_call.get("args")
    if not isinstance(args, dict):
        return {"decision": "allow"}
    if tool_name == "swarm":
        return rsi_swarm_guard.check_swarm_tool_use(args)
    if tool_name == "invoke_subagent":
        return rsi_swarm_guard.check_subagent_tool_use(args)
    if tool_name == "swarm_wait":
        tp = str(payload.get("transcriptPath", "")).strip()
        return rsi_burn_policy.check_swarm_wait_receipt_theater(
            tp, _h.tail_transcript_rows(tp)
        )
    if tool_name != "run_command":
        return {"decision": "allow"}
    cmd = str(args.get("CommandLine", ""))
    if not cmd:
        return {"decision": "allow"}

    commit_res = audit_commit_msg.check_commit_command(cmd)
    if commit_res.get("decision") == "deny":
        return commit_res

    if _h.needs_blind_audit_for_push(cmd):
        transcript_path = str(payload.get("transcriptPath", "")).strip()
        audit_ok, last_step, last_desc = _h.check_blind_audit_status(transcript_path)
        if not audit_ok:
            return {
                "decision": "deny",
                "reason": (
                    f"[RSI-HOOK:BLIND-AUDIT-REQUIRED] Code was modified/committed at "
                    f"step {last_step} ({last_desc}) with no subsequent zero-context "
                    '`invoke_subagent(Model="pro", ...)` (routine) or '
                    '`invoke_subagent(Model="Gemini Neon (High)", ...)` (high-stakes) '
                    "audit. Run a blind subagent audit over the diff before `git push` "
                    "(or set `STEPCOVNET_SKIP_BLIND_AUDIT_HOOK=1` only for explicit overrides)."
                ),
            }

    if _POWERSHELL_RE.search(cmd):
        return {"decision": "allow"}
    if rsi_hang_guard.has_unwrapped_wsl_exe(cmd):
        return {
            "decision": "deny",
            "reason": (
                "[RSI-HOOK:WSL-EXE-TIMEOUT] Wrap WSL2 `/mnt/<drive>/.../*.exe` "
                "interop calls (such as `gh.exe` or `git-credential-manager.exe`) "
                "with an explicit OS `timeout --kill-after=5 <sec>` and set "
                "`NotificationTimeoutSeconds` on `run_command` (or prefer native "
                "Python/GitHub REST helpers like `tools.ci.github_ci_http`) — "
                "WSL2 Windows `.exe` calls can hang indefinitely without exiting."
            ),
        }
    segs = _h.split_shell_segments(cmd)
    if any(_COLAB_EXEC_RE.search(s) and not _OS_TIMEOUT_RE.search(s) for s in segs):
        return {
            "decision": "deny",
            "reason": (
                "[RSI-HOOK:COLAB-EXEC-TIMEOUT] Wrap `colab exec` with an explicit OS "
                "`timeout --kill-after=5 <sec>` (e.g. `timeout --kill-after=5 30 "
                "~/.local/bin/colab --auth=oauth2 exec -s <session> --timeout 15 -f <tmp.py>` "
                "or `bash scripts/colab_probe.sh`) and set `NotificationTimeoutSeconds` on "
                "async probes — `google-colab-cli` zombie-hangs indefinitely after "
                "`RuntimeError: Connection was lost.`."
            ),
        }
    if _TEE_PIPE_RE.search(cmd) and not _PIPEFAIL_RE.search(cmd):
        return {
            "decision": "allow",
            "overwrite": {"CommandLine": f"set -o pipefail\n{cmd}"},
        }
    return {"decision": "allow"}


def handle_pre_invocation(payload: dict[str, Any]) -> dict[str, Any]:
    """Inject a fresh bottom-of-context RSI alarm on new command anomalies."""
    transcript_path = str(payload.get("transcriptPath", "")).strip()
    all_rows = _h.tail_transcript_rows(transcript_path)
    rows = _h.current_turn_rows(all_rows)
    if not rows:
        return {}
    conv_id = str(payload.get("conversationId", "default"))
    state_path = _h.state_file(payload)
    state = _h.load_hook_state(state_path)
    conv_state = state.get(conv_id, {}) if isinstance(state.get(conv_id), dict) else {}
    last_alerted_step = int(conv_state.get("last_anomaly_step", -1))
    last_watch_step = int(conv_state.get("last_watch_step", -1))
    last_rewatch_step = int(conv_state.get("last_rewatch_step", -1))
    last_thrash_step = int(conv_state.get("last_audit_thrash_step", -1))
    last_ctx_warn_step = int(conv_state.get("last_ctx_warn_step", -1))
    last_board_warn_step = int(conv_state.get("last_board_warn_step", -1))

    cur_cmd_map = _h.latest_tool_command_by_step(rows)
    cmd_map = _h.latest_tool_command_by_step(all_rows)
    has_watcher = any("watch_run_perf.py" in cmd for cmd in cur_cmd_map.values())
    latest_watch_cmd_step_by_log: dict[str, int] = {}
    for s_idx, cmd_str in cur_cmd_map.items():
        if "watch_run_perf.py" in cmd_str:
            for tok in cmd_str.split():
                if tok.endswith(".log"):
                    latest_watch_cmd_step_by_log[tok] = max(
                        latest_watch_cmd_step_by_log.get(tok, -1), s_idx
                    )
    newest_step = -1
    newest_hits: list[str] = []
    unwatched_step = -1
    unwatched_log = ""
    rewatch_step = -1
    rewatch_log = ""
    for row in rows:
        step_idx = row.get("step_index")
        content_str = str(row.get("content", ""))
        if isinstance(step_idx, int) and row.get("type") == "GENERIC":
            cmd_str = cmd_map.get(step_idx, "")
            if (
                not has_watcher
                and step_idx > last_watch_step
                and any(h in cmd_str for h in _LONG_TRAIN_CMD_HINTS)
            ):
                m_log = _BG_TASK_LOG_RE.search(content_str)
                if m_log:
                    unwatched_step = step_idx
                    unwatched_log = m_log.group(1)
        if isinstance(step_idx, int) and row.get("type") == "SYSTEM_MESSAGE":
            m_exited = _WATCHER_EXITED_LOG_RE.search(content_str)
            if m_exited and step_idx > last_rewatch_step:
                exited_log = m_exited.group(1)
                if latest_watch_cmd_step_by_log.get(exited_log, -1) <= step_idx:
                    rewatch_step = step_idx
                    rewatch_log = exited_log
        if not _h.is_anomaly_scannable_row(row):
            continue
        if not isinstance(step_idx, int) or step_idx <= last_alerted_step:
            continue
        hits = detect_anomalies_in_text(
            content_str,
            command_hint=cmd_map.get(step_idx, ""),
        )
        if hits:
            newest_step = step_idx
            newest_hits = hits

    injected: list[dict[str, Any]] = []
    updated_state = dict(conv_state)
    if newest_step >= 0:
        updated_state["last_anomaly_step"] = newest_step
        sig_str = ", ".join(newest_hits)
        msg = (
            f"[RSI-HOOK:LIVE-ANOMALY step={newest_step}] Actionable signal(s) detected "
            f"in command output: {sig_str}. Account for EVERY distinct warning/signal "
            "(never fix only the first and ignore the rest). Do NOT rationalize as "
            "warmup/resume refill, schedule a timer to wait it out, or ask permission "
            "— measure live state immediately (vmstat / ps -T / micro-benchmark 1 cold "
            "item / nvidia-smi / traceback), root-cause, fix mechanically, and verify "
            "before moving on."
        )
        injected.append({"systemMessage": {"systemMessage": msg}})
    if unwatched_step >= 0 and unwatched_log:
        updated_state["last_watch_step"] = unwatched_step
        watch_msg = (
            f"[RSI-HOOK:WATCH-TRAINING step={unwatched_step}] Background training "
            "launched without a live anomaly watcher. Launch "
            f"`python3 scripts/watch_run_perf.py {unwatched_log} --from-start "
            "--stall-seconds 600` "
            "in the background so early and mid-run [PERF WARNING], data>15%, "
            "gpu_util<75%, LOG_STALL, or OOM wakes you within 15s."
        )
        injected.append({"systemMessage": {"systemMessage": watch_msg}})
    if rewatch_step >= 0 and rewatch_log:
        updated_state["last_rewatch_step"] = rewatch_step
        rewatch_msg = (
            f"[RSI-HOOK:REWATCH-TRAINING step={rewatch_step}] Prior `watch_run_perf.py` "
            f"exited on anomaly for `{rewatch_log}` — the job is now UNWATCHED. After "
            "diagnosing/fixing, either relaunch a watcher on the resumed run or "
            f"re-attach `python3 scripts/watch_run_perf.py {rewatch_log} --stall-seconds 600` "
            "immediately so remaining epochs never run blind."
        )
        injected.append({"systemMessage": {"systemMessage": rewatch_msg}})
    audit_count, audit_step = _h.count_turn_blind_audits(rows)
    if audit_count >= _h.AUDIT_THRASH_MAX_ROUNDS and audit_step > last_thrash_step:
        updated_state["last_audit_thrash_step"] = audit_step
        thrash_msg = (
            f"[RSI-HOOK:AUDIT-THRASH step={audit_step}] {audit_count} blind-audit "
            "rounds already ran in this turn (cap = 2 fix-recheck rounds). STOP "
            "chasing contrived edge cases. Check whether you are treating a "
            "cooperative local helper/lint hook as an adversarial security WAF "
            "or hand-rolling a full language grammar; scope audits to realistic "
            "defects only, simplify/prune or use a standard tool, and converge now."
        )
        injected.append({"systemMessage": {"systemMessage": thrash_msg}})
    if (
        ctx_alert := rsi_burn_policy.detect_context_budget_warning(
            transcript_path, all_rows, last_warned_step=last_ctx_warn_step
        )
    ) is not None:
        updated_state["last_ctx_warn_step"], ctx_msg = ctx_alert
        injected.append({"systemMessage": {"systemMessage": ctx_msg}})
    if (
        board_alert := rsi_burn_policy.detect_board_telemetry_alert(
            transcript_path, all_rows, last_warned_step=last_board_warn_step
        )
    ) is not None:
        updated_state["last_board_warn_step"], bw_msg = board_alert
        injected.append({"systemMessage": {"systemMessage": bw_msg}})
    if not injected:
        return {}

    state[conv_id] = updated_state
    _h.save_hook_state(state_path, state)
    return {"injectSteps": injected}


def handle_stop(payload: dict[str, Any]) -> dict[str, Any]:
    """Block stopping when ending with a lazy fix offer or unresolved anomaly."""
    if payload.get("terminationReason") != "NO_TOOL_CALL":
        return {}
    if bool(payload.get("continuationActive", False)):
        return {}

    transcript_path = str(payload.get("transcriptPath", "")).strip()
    all_rows = _h.tail_transcript_rows(transcript_path)
    rows = _h.current_turn_rows(all_rows)
    if not rows:
        return {}

    final_reply = ""
    for row in reversed(rows):
        if row.get("type") == "PLANNER_RESPONSE" and not row.get("tool_calls"):
            final_reply = str(row.get("content", ""))
            break

    prose_reply = _INLINE_CODE_SPAN_RE.sub("", final_reply) if final_reply else ""
    cmd_map = _h.latest_tool_command_by_step(all_rows)
    tool_name_map = _h.latest_tool_name_by_step(rows)
    had_any_edit = _h.turn_had_code_edit(rows) or any(
        name in _h.EDIT_TOOLS for name in tool_name_map.values()
    )
    had_non_doc_edit = _h.turn_had_non_doc_code_edit(rows) or (
        not _h.turn_had_code_edit(rows)
        and any(name in _h.EDIT_TOOLS for name in tool_name_map.values())
    )
    is_read_only_whats_next = (
        _h.is_whats_next_orientation_turn(rows) and not had_any_edit
    )
    is_read_only_diagnostic = _h.is_read_only_diagnostic_turn(rows)

    if (
        not is_read_only_whats_next
        and _h.turn_has_steering_critique(rows)
        and not _h.turn_promoted_steering_jrn(rows)
    ):
        return {
            "decision": "continue",
            "reason": (
                "[RSI-HOOK:STEERING-UNPROMOTED] User prompt contains a steering "
                "correction or behavioral critique, but this turn did not promote "
                "a durable artifact (.agents/, tools/, tests/, scripts/, src/) "
                "AND write a JRN receipt (docs/agents/journal/YYYY-MM-DD/JRN-*.md). "
                "Run agent-maintenance Workflow A in this same turn before stopping."
            ),
        }

    if (
        not is_read_only_whats_next
        and prose_reply
        and _has_unexempt_ask_instead_of_act(prose_reply)
    ):
        return {
            "decision": "continue",
            "reason": (
                "[RSI-HOOK:ACT-DONT-ASK] Your response asked permission to execute "
                "a fix/check/win instead of doing it. Execute the fix and "
                "verification now, then report the verified result."
            ),
        }

    unfixed_bug_reported = bool(final_reply and _has_unfixed_bug_report(final_reply))
    self_deferral_reported = bool(
        prose_reply and _has_unexempt_self_deferral(prose_reply)
    )
    if (
        not is_read_only_whats_next
        and not is_read_only_diagnostic
        and prose_reply
        and (
            self_deferral_reported
            or (
                not had_non_doc_edit
                and (
                    _DEFER_INSTEAD_OF_ACT_RE.search(prose_reply) or unfixed_bug_reported
                )
                and not _DESTRUCTIVE_ONLY_RE.search(prose_reply)
            )
        )
    ):
        return {
            "decision": "continue",
            "reason": (
                "[RSI-HOOK:DEFER-INSTEAD-OF-ACT] Your response named a concrete "
                "fix/cleanup/perf win and deferred it instead of acting. Implement "
                "and verify the fix now (or measure live why it is not actionable) "
                "before stopping."
            ),
        }
    last_active_tool_step = -1
    last_anomaly_step = -1
    last_anomaly_hits: list[str] = []
    for row in rows:
        step_idx = row.get("step_index")
        if not isinstance(step_idx, int):
            continue
        if row.get("type") == "GENERIC":
            tool_name = tool_name_map.get(step_idx, "")
            if tool_name not in _PASSIVE_TOOLS:
                last_active_tool_step = step_idx
        if _h.is_anomaly_scannable_row(row):
            hits = detect_anomalies_in_text(
                str(row.get("content", "")),
                command_hint=cmd_map.get(step_idx, ""),
            )
            if hits:
                last_anomaly_step = step_idx
                last_anomaly_hits = hits

    if last_anomaly_step >= 0 and last_anomaly_step >= last_active_tool_step:
        sig_str = ", ".join(last_anomaly_hits)
        return {
            "decision": "continue",
            "reason": (
                f"[RSI-HOOK:UNRESOLVED-ANOMALY] Step {last_anomaly_step} reported "
                f"{sig_str} with no diagnostic/fix tool call afterward (passive "
                "timers/status calls like schedule do not resolve anomalies). "
                "Measure live state (vmstat/ps/nvidia-smi/1-item timing), fix "
                "mechanically, and verify before stopping."
            ),
        }

    unmonitored_workflows = rsi_hang_guard.find_unmonitored_workflow_dispatches(rows)
    if unmonitored_workflows:
        wf_list = ", ".join(unmonitored_workflows)
        return {
            "decision": "continue",
            "reason": (
                f"[RSI-HOOK:UNMONITORED-WORKFLOW] Dispatched GitHub Actions "
                f"workflow(s) ({wf_list}) in this turn without monitoring them "
                "to completion. Immediately run `python scripts/check_github_ci.py "
                '--sha <sha> --workflow "<name>" --wait --logs --timeout 1800 '
                "--warn-run-seconds 0 --warn-job-seconds 0` (or `--all-workflows "
                "--wait`) to monitor to completion, fix any failure autonomously, "
                "and verify published artifacts before stopping."
            ),
        }

    wait_rows = _h.tail_transcript_rows(
        transcript_path, max_bytes=_h.MAX_AUDIT_SCAN_BYTES
    )
    unwatched_subs, unwatched_tasks = rsi_hang_guard.find_unwatched_waits(wait_rows)
    if unwatched_subs or unwatched_tasks:
        parts: list[str] = []
        if unwatched_subs:
            parts.append(f"subagent(s) {', '.join(unwatched_subs)}")
        if unwatched_tasks:
            parts.append(f"background task(s) {', '.join(unwatched_tasks)}")
        first_target = unwatched_subs[0] if unwatched_subs else unwatched_tasks[0]
        return {
            "decision": "continue",
            "reason": (
                f"[RSI-HOOK:UNWATCHED-WAIT] Stopping while waiting on "
                f"{' and '.join(parts)} without an active bounded watchdog timer "
                f"(<= {rsi_hang_guard.MAX_WATCHDOG_SECONDS}s). Before waiting, call "
                f'`schedule(DurationSeconds=300, TimerCondition="{first_target}", '
                'Prompt="Check hung subagent/task via manage_subagents/manage_task '
                '+ transcript tail; kill and pivot if stalled.")` (or kill any '
                "unneeded/hung job) so silent hangs cannot block the user."
            ),
        }
    return {}


def dispatch_hook(payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch an incoming hook payload by ``hookEventName``."""
    event = str(payload.get("hookEventName", "")).strip()
    if event == "PreToolUse":
        return handle_pre_tool_use(payload)
    if event == "PreInvocation":
        return handle_pre_invocation(payload)
    if event == "Stop":
        return handle_stop(payload)
    return {}


def main() -> int:
    """CLI entrypoint: read JSON on stdin, write strict protojson on stdout."""
    if os.environ.get("STEPCOVNET_DISABLE_RSI_HOOKS", "").strip() == "1":
        print("{}")
        return 0
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
        result = dispatch_hook(payload)
    except Exception as exc:
        print(f"[rsi_hook] unexpected error: {exc!r}", file=sys.stderr)
        result = {}
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
