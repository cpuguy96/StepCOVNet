"""Stdlib-only quote/heredoc-aware shell splitter and git invocation parser."""

from __future__ import annotations

import io
import os
import pathlib
import re
import shlex

_SKIP_PUSH_FLAGS = frozenset({"--dry-run", "--help", "-h", "-n"})
_SKIP_COMMIT_FLAGS = frozenset({"--dry-run", "--help", "-h"})
_GIT_VALUE_GLOBAL_OPTS = frozenset(
    {
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--super-prefix",
        "--config-env",
    }
)
_GIT_INFO_OPTS = frozenset({"--help", "-h", "--version", "-v"})
_ENV_VALUE_OPTS = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"})
_COMMIT_VALUE_OPTS = frozenset(
    {
        "-m",
        "--message",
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
        "--strategy",
        "-s",
        "--strategy-option",
        "-X",
        "--into-name",
    }
)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=(.*)$", re.DOTALL)
_ARITH_PREFIX_KEYWORDS = frozenset(
    {"if", "elif", "while", "until", "!", "for", "then", "do", "else", "time"}
)


def _is_arith_double_paren(cmd: str, pos: int) -> bool:
    """Return True if ``((`` at ``pos`` closes as bash ``((...))`` arithmetic."""
    n = len(cmd)
    j = pos + 2
    depth = 2
    in_sq = False
    in_dq = False
    while j < n:
        c = cmd[j]
        if in_sq:
            if c == "'":
                in_sq = False
            j += 1
            continue
        if in_dq:
            if c == "\\" and j + 1 < n:
                j += 2
                continue
            if c == '"':
                in_dq = False
            j += 1
            continue
        if c == "\\" and j + 1 < n:
            j += 2
            continue
        if c == "'":
            in_sq = True
        elif c == '"':
            in_dq = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 1:
                return j + 1 < n and cmd[j + 1] == ")"
        j += 1
    return False


def _parse_heredoc_delimiter(cmd: str, pos: int) -> tuple[str, bool, int] | None:
    """Parse ``<<[-] word`` at ``pos`` into ``(delimiter, strip_tabs, end)``."""
    n = len(cmd)
    i = pos + 2
    strip_tabs = False
    if i < n and cmd[i] == "-":
        strip_tabs = True
        i += 1
    while i < n and cmd[i] in (" ", "\t"):
        i += 1
    delim_parts: list[str] = []
    consumed_any = False
    quote: str | None = None
    while i < n:
        ch = cmd[i]
        if quote == "'":
            if ch == "'":
                quote = None
            else:
                delim_parts.append(ch)
            i += 1
            continue
        if quote == '"':
            if ch == "\\" and i + 1 < n:
                nxt = cmd[i + 1]
                if nxt == "\n":
                    i += 2
                    continue
                if nxt in ('"', "\\", "$", "`"):
                    delim_parts.append(nxt)
                else:
                    delim_parts.append(ch)
                    delim_parts.append(nxt)
                i += 2
                continue
            if ch == '"':
                quote = None
            else:
                delim_parts.append(ch)
            i += 1
            continue
        if ch in (" ", "\t", "\n", ";", "|", "&", "<", ">", "(", ")"):
            break
        if ch in ("'", '"'):
            quote = ch
            consumed_any = True
            i += 1
            continue
        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = cmd[i + 1]
            if nxt == "\n":
                i += 2
                continue
            delim_parts.append(nxt)
            consumed_any = True
            i += 2
            continue
        delim_parts.append(ch)
        consumed_any = True
        i += 1
    if not consumed_any or quote is not None:
        return None
    return ("".join(delim_parts), strip_tabs, i)


def _strip_grouping_tokens(seg: str) -> str:
    """Strip unbalanced leading ``(``/``{`` and trailing ``)``/``}`` grouping tokens."""
    seg = seg.strip()
    while seg and seg[0] in ("(", "{"):
        seg = seg[1:].lstrip()
    while seg:
        if (seg[-1] == ")" and seg.count(")") > seg.count("(")) or (
            seg[-1] == "}" and seg.count("}") > seg.count("{")
        ):
            seg = seg[:-1].rstrip()
        else:
            break
    return seg


def split_shell_segments(cmd: str) -> list[str]:
    """Split shell command into segments, ignoring quotes, comments, and heredocs."""
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    arith_parens: list[int] = []
    paren_stack: list[str] = []
    brace_depth = 0
    pending_heredocs: list[tuple[str, bool]] = []
    i = 0
    n = len(cmd)

    def _flush() -> None:
        seg = _strip_grouping_tokens("".join(buf))
        if seg:
            segments.append(seg)
        buf.clear()

    while i < n:
        ch = cmd[i]
        if quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = None
            i += 1
            continue
        if quote == '"':
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(cmd[i + 1])
                i += 2
                continue
            if ch == '"':
                quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(cmd[i + 1])
            i += 2
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "#" and (not buf or buf[-1].isspace()):
            while i < n and cmd[i] != "\n":
                i += 1
            continue
        if cmd.startswith("$((", i):
            arith_parens.append(2)
            buf.append("$((")
            i += 3
            continue
        if arith_parens:
            if ch == "(":
                arith_parens[-1] += 1
            elif ch == ")":
                arith_parens[-1] -= 1
                if arith_parens[-1] == 0:
                    arith_parens.pop()
            buf.append(ch)
            i += 1
            continue
        if cmd.startswith("<<<", i):
            buf.append("<<<")
            i += 3
            continue
        if (
            ch == "<"
            and i + 1 < n
            and cmd[i + 1] == "<"
            and (parsed_hd := _parse_heredoc_delimiter(cmd, i)) is not None
        ):
            delim, strip_tabs, hd_end = parsed_hd
            pending_heredocs.append((delim, strip_tabs))
            buf.append(cmd[i:hd_end])
            i = hd_end
            continue
        if ch == "(":
            buf_tokens = "".join(buf).split()
            is_kw_prefix = bool(buf_tokens) and all(
                t in _ARITH_PREFIX_KEYWORDS for t in buf_tokens
            )
            if (
                cmd.startswith("((", i)
                and (not buf or buf[-1].isspace() or is_kw_prefix)
                and _is_arith_double_paren(cmd, i)
            ):
                arith_parens.append(2)
                buf.append("((")
                i += 2
                continue
            is_non_subshell = bool(paren_stack and paren_stack[-1] == "other") or (
                bool(buf) and not buf[-1].isspace() and not is_kw_prefix
            )
            if is_non_subshell:
                paren_stack.append("other")
                buf.append(ch)
            else:
                _flush()
                paren_stack.append("subshell")
            i += 1
            continue
        if ch == ")" and paren_stack:
            kind = paren_stack.pop()
            if kind == "subshell":
                _flush()
            else:
                buf.append(ch)
            i += 1
            continue
        if ch == "{" and (not paren_stack or paren_stack[-1] == "subshell"):
            next_ch = cmd[i + 1] if i + 1 < n else ""
            if (not buf or all(c.isspace() for c in buf)) and next_ch.isspace():
                _flush()
                brace_depth += 1
                i += 1
                continue
        if (
            ch == "}"
            and brace_depth > 0
            and (not paren_stack or paren_stack[-1] == "subshell")
            and (not buf or buf[-1].isspace())
        ):
            _flush()
            brace_depth -= 1
            i += 1
            continue
        if ch in (";", "\n"):
            _flush()
            i += 1
            if ch == "\n" and pending_heredocs:
                for delim, strip_tabs in pending_heredocs:
                    while i < n:
                        nl = cmd.find("\n", i)
                        line = cmd[i:] if nl == -1 else cmd[i:nl]
                        i = n if nl == -1 else nl + 1
                        cmp_line = line.lstrip("\t") if strip_tabs else line
                        if cmp_line == delim:
                            break
                pending_heredocs.clear()
            continue
        if ch == "&":
            prev_ch = cmd[i - 1] if i > 0 else ""
            next_ch = cmd[i + 1] if i + 1 < n else ""
            if next_ch == "&":
                _flush()
                i += 2
                continue
            if prev_ch not in (">", "<") and next_ch != ">":
                _flush()
                i += 1
                continue
        if ch == "|":
            _flush()
            i += 2 if (i + 1 < n and cmd[i + 1] == "|") else 1
            continue
        buf.append(ch)
        i += 1
    _flush()
    return segments


def _tokenize_segment(seg: str) -> list[str]:
    stream = io.StringIO(seg)
    lexer = shlex.shlex(stream, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    tokens: list[str] = []
    while True:
        pos = stream.tell() - len(getattr(lexer, "pushback", ()))
        try:
            tok = lexer.get_token()
        except ValueError:
            tokens.extend(seg[max(0, pos) :].split())
            break
        if tok is None:
            break
        tokens.append(tok)
    return tokens


def resolve_segment_executable(
    seg: str,
) -> tuple[dict[str, str], str, list[str]] | None:
    """Strip leading env/command wrappers and return ``(env_vars, exe, rest)``."""
    tokens = _tokenize_segment(seg)
    env_vars: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if m_env := _ENV_ASSIGN_RE.match(tok):
            env_vars[tok.split("=", 1)[0]] = m_env.group(1)
            i += 1
            continue
        if tok == "command":
            i += 1
            while i < len(tokens) and tokens[i].startswith("-") and tokens[i] != "--":
                if "v" in tokens[i] or "V" in tokens[i]:
                    return None
                i += 1
            if i < len(tokens) and tokens[i] == "--":
                i += 1
            continue
        if tok == "env":
            i += 1
            while i < len(tokens):
                et = tokens[i]
                if et == "--":
                    i += 1
                    break
                if et in _ENV_VALUE_OPTS:
                    i += 2
                    continue
                if et.startswith("-"):
                    i += 1
                    continue
                if m_env := _ENV_ASSIGN_RE.match(et):
                    env_vars[et.split("=", 1)[0]] = m_env.group(1)
                    i += 1
                    continue
                break
            continue
        break
    if i >= len(tokens):
        return None
    return (env_vars, tokens[i], tokens[i + 1 :])


def parse_git_invocation(seg: str) -> tuple[dict[str, str], str, list[str]] | None:
    """Return ``(env_vars, subcmd, rest)`` if ``seg`` executes git, else ``None``."""
    resolved = resolve_segment_executable(seg)
    if resolved is None:
        return None
    env_vars, exe, args = resolved
    if pathlib.PurePosixPath(exe).name != "git":
        return None
    i = 0
    while i < len(args):
        gt = args[i]
        if gt in _GIT_INFO_OPTS:
            return None
        if gt in _GIT_VALUE_GLOBAL_OPTS:
            i += 2
            continue
        if gt.startswith("-") and gt != "--":
            i += 1
            continue
        return (env_vars, gt, args[i + 1 :])
    return None


def has_skip_flag(
    args: list[str],
    *,
    skip_flags: frozenset[str],
    value_opts: frozenset[str] = frozenset(),
) -> bool:
    """Return True if any non-message, pre-``--`` flag is in ``skip_flags``."""
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if tok in value_opts:
            i += 2
            continue
        if tok in skip_flags:
            return True
        i += 1
    return False


def needs_blind_audit_for_push(cmd: str) -> bool:
    """Return True when ``cmd`` runs a real ``git push`` without skip flags/env."""
    if os.environ.get("STEPCOVNET_SKIP_BLIND_AUDIT_HOOK", "").strip() == "1":
        return False
    for seg in split_shell_segments(cmd):
        parsed = parse_git_invocation(seg)
        if parsed is None:
            continue
        env_vars, subcmd, rest = parsed
        if subcmd != "push" or has_skip_flag(rest, skip_flags=_SKIP_PUSH_FLAGS):
            continue
        if env_vars.get("STEPCOVNET_SKIP_BLIND_AUDIT_HOOK", "").strip() == "1":
            continue
        return True
    return False


def is_git_commit_like_command(cmd: str) -> bool:
    """Return True when ``cmd`` executes ``git commit``, ``cherry-pick``, or ``merge``."""
    for seg in split_shell_segments(cmd):
        parsed = parse_git_invocation(seg)
        if parsed is None:
            continue
        _, subcmd, rest = parsed
        if subcmd in {"commit", "cherry-pick", "merge"} and not has_skip_flag(
            rest, skip_flags=_SKIP_COMMIT_FLAGS, value_opts=_COMMIT_VALUE_OPTS
        ):
            return True
    return False
