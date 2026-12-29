"""Block accidental GitHub auto-links (``PR #N``, bare ``#<digits>``) in commits.

Shared by ``scripts/git_hooks/commit-msg`` and ``tools.agent.rsi_hook`` (PreToolUse)
so internal swarm task/PR/board/finding numbers never auto-link to unrelated
GitHub issues or pull requests.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys
from typing import Any

from tools.agent import rsi_shell_parse

ALLOW_ENV_VAR = "STEPCOVNET_ALLOW_GH_REF"

_URL_RE = re.compile(r"https?://\S+")
_GH_NUM_REF_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_#])#(\d+)|(?i:\bPR)#(\d+))(?![A-Za-z0-9_])"
)
_EXPLICIT_GH_PREFIX_RE = re.compile(
    r"(?:"
    r"\b(?:closes|closed|fixes|fixed|resolves|resolved|refs|ref)"
    r"(?:[ \t]+(?:issues?|prs?|pull[ \t]+requests?))?"
    r"|\bissues?"
    r"|\b(?:github|gh|dependabot)(?:[ \t]+(?:issues?|prs?|pull[ \t]+requests?|alerts?))?"
    r"|\bcodeql(?:[ \t]+[A-Za-z0-9_./-]+){0,2}"
    r"|\bmerge[ \t]+pull[ \t]+request"
    r")(?:[ \t]*:[ \t]*|[ \t]+)$",
    re.IGNORECASE,
)
_CHAIN_CONNECTOR_RE = re.compile(
    r"^[ \t]*(?:,[ \t]*and|,|and|&|/|-|–|—|\.\.)[ \t]*$", re.I
)

_COMMIT_SUBCMDS = frozenset({"commit", "merge"})
_COMMIT_SKIP_FLAGS = frozenset({"--dry-run", "--help", "-h"})
_COMMIT_ONLY_VALUE_OPTS = frozenset(
    {
        "-F",
        "--file",
        "-C",
        "--reuse-message",
        "-c",
        "--reedit-message",
        "--author",
        "--date",
        "--template",
        "-t",
        "--fixup",
        "--squash",
        "--cleanup",
        "--trailer",
        "--pathspec-from-file",
    }
)
_MERGE_ONLY_VALUE_OPTS = frozenset(
    {
        "-F",
        "--file",
        "--cleanup",
        "--strategy",
        "-s",
        "--strategy-option",
        "-X",
        "--into-name",
    }
)
_SHORT_COMMIT_FLAGS = frozenset("asnevqpoiS")


def strip_git_commit_comments(message: str) -> str:
    """Strip git commit template comment lines and everything below scissor lines.

    Preserves lines starting directly with ``#<digits>`` (e.g. ``#155 fix``) so
    accidental numeric references at column 0 are still audited.
    """
    kept: list[str] = []
    for line in message.splitlines():
        if line.startswith("#") and ">8" in line and "---" in line:
            break
        if line == "#" or line.startswith(("# ", "#\t", "#-")):
            continue
        kept.append(line)
    return "\n".join(kept)


def find_disallowed_github_refs(message: str) -> list[str]:
    """Return disallowed ``#<digits>`` / ``PR#<digits>`` tokens in ``message``.

    Allows StepMania tags (``#TITLE``, ``#BGCHANGES``), alphanumeric IDs
    (``#14A``), URLs, and explicitly prefixed GitHub references (``Closes #N``,
    ``Fixes #N``, ``Resolves #N``, ``Refs #N``, ``Issue #N``, ``GitHub PR #N``,
    ``GH #N``, ``Dependabot PRs #36-#38``, ``CodeQL py/redos #51``, and
    ``Merge pull request #N``). Rejects bare ``PR #N``, ``PR#N``, singular
    ``fix #N``, and bare internal ``#<digits>`` references.
    """
    cleaned = strip_git_commit_comments(message)
    disallowed: list[str] = []
    for raw_line in cleaned.splitlines():
        line = _URL_RE.sub("", raw_line)
        last_allowed_end = -1
        for match in _GH_NUM_REF_RE.finditer(line):
            prefix = line[: match.start()]
            is_chained = last_allowed_end >= 0 and bool(
                _CHAIN_CONNECTOR_RE.match(line[last_allowed_end : match.start()])
            )
            if is_chained or _EXPLICIT_GH_PREFIX_RE.search(prefix):
                last_allowed_end = match.end()
                continue
            last_allowed_end = -1
            token = match.group(0)
            pr_prefix = re.search(r"\bPR[ \t]+$", prefix, re.IGNORECASE)
            if pr_prefix and not token.lower().startswith("pr#"):
                token = f"{prefix[pr_prefix.start() :]}{token}"
            if token not in disallowed:
                disallowed.append(token)
    return disallowed


def format_violation_message(bad_refs: list[str]) -> str:
    """Format a concise actionable explanation for disallowed commit refs."""
    joined = ", ".join(repr(ref) for ref in bad_refs)
    return (
        f"[RSI-HOOK:COMMIT-NO-FAKE-GH-REF] Disallowed commit reference(s) {joined}: "
        "GitHub auto-links `#<digits>` (and `PR #N` / `fix #N`) in commit messages "
        "to real GitHub issues/PRs (and `fix #N` can auto-close them). Use plain "
        "non-hash labels for internal swarm/audit IDs (e.g. `patch-16`, `finding 2`, "
        "`board msg 155`, `Pivot 3`, `top-1`), or an explicit GitHub prefix when "
        "referencing a real GitHub item (`Closes #N`, `Fixes #N`, `Issue #N`, "
        "`GitHub PR #N`, `CodeQL #N`, `Dependabot PRs #N-#M`). Set "
        f"`{ALLOW_ENV_VAR}=1` only for intentional manual overrides."
    )


def extract_git_commit_messages(cmd: str) -> list[str]:
    """Extract inline ``-m`` / ``--message`` values from ``git commit``/``merge`` commands."""
    if os.environ.get(ALLOW_ENV_VAR, "").strip() == "1":
        return []
    messages: list[str] = []
    for seg in rsi_shell_parse.split_shell_segments(cmd):
        parsed = rsi_shell_parse.parse_git_invocation(seg)
        if parsed is None:
            continue
        env_vars, subcmd, rest = parsed
        if subcmd not in _COMMIT_SUBCMDS or (
            env_vars.get(ALLOW_ENV_VAR, "").strip() == "1"
        ):
            continue
        other_value_opts = (
            _MERGE_ONLY_VALUE_OPTS if subcmd == "merge" else _COMMIT_ONLY_VALUE_OPTS
        )
        if rsi_shell_parse.has_skip_flag(
            rest,
            skip_flags=_COMMIT_SKIP_FLAGS,
            value_opts=other_value_opts | frozenset({"-m", "--message"}),
        ):
            continue
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok == "--":
                break
            if tok in ("-m", "--message"):
                if i + 1 < len(rest):
                    messages.append(rest[i + 1])
                i += 2
                continue
            if tok.startswith("--message="):
                messages.append(tok.split("=", 1)[1])
                i += 1
                continue
            if tok in other_value_opts:
                i += 2
                continue
            if tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
                j = 1
                while j < len(tok) and tok[j] in _SHORT_COMMIT_FLAGS:
                    j += 1
                if j < len(tok) and tok[j] == "m":
                    tail = tok[j + 1 :]
                    if tail:
                        messages.append(tail)
                        i += 1
                    else:
                        if i + 1 < len(rest):
                            messages.append(rest[i + 1])
                        i += 2
                    continue
            i += 1
    return messages


def check_commit_command(cmd: str) -> dict[str, Any]:
    """Return a PreToolUse allow/deny decision for ``git commit``/``merge`` commands."""
    bad_refs: list[str] = []
    for msg in extract_git_commit_messages(cmd):
        for ref in find_disallowed_github_refs(msg):
            if ref not in bad_refs:
                bad_refs.append(ref)
    if bad_refs:
        return {"decision": "deny", "reason": format_violation_message(bad_refs)}
    return {"decision": "allow"}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/git_hooks/commit-msg`` and direct audits."""
    parser = argparse.ArgumentParser(
        description="Reject internal PR #N / bare #<digits> auto-links in commit messages."
    )
    parser.add_argument(
        "msg_file",
        nargs="?",
        help="Path to the commit message file passed by git's commit-msg hook.",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Audit an inline commit message string instead of reading a file.",
    )
    args = parser.parse_args(argv)
    if os.environ.get(ALLOW_ENV_VAR, "").strip() == "1":
        return 0
    if args.text is not None:
        message = args.text
    elif args.msg_file:
        message = pathlib.Path(args.msg_file).read_text(
            encoding="utf-8", errors="replace"
        )
    else:
        parser.error("Provide a commit message file path or --text.")
    bad_refs = find_disallowed_github_refs(message)
    if bad_refs:
        print(format_violation_message(bad_refs), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
