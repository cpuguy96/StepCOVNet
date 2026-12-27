from __future__ import annotations

import os
from unittest import mock

from tools.agent import rsi_shell_parse as rsp


def test_is_arith_double_paren_and_heredoc_delimiters() -> None:
    assert rsp._is_arith_double_paren("((a + 1))", 0) is True
    assert rsp._is_arith_double_paren("((')' + \"\\a)\" + \\)))", 0) is True
    assert rsp._is_arith_double_paren("((a + (b))", 0) is False
    assert rsp._is_arith_double_paren("((a + 1)", 0) is False
    assert rsp._is_arith_double_paren("(('unterminated", 0) is False
    assert rsp._is_arith_double_paren('(("unterminated\\', 0) is False

    # Heredoc delimiter variants: strip tabs, quoted single/double, escapes, unterminated.
    assert rsp._parse_heredoc_delimiter("<<- 'EOF'", 0) == ("EOF", True, 9)
    assert rsp._parse_heredoc_delimiter('<< "E\\$F\\nX"', 0) == ("E$F\\nX", False, 12)
    assert rsp._parse_heredoc_delimiter('<< "A\\\nB"', 0) == ("AB", False, 9)
    assert rsp._parse_heredoc_delimiter("<< \\E\\\nOF", 0) == ("EOF", False, 9)
    assert rsp._parse_heredoc_delimiter("<< \\", 0) is None
    assert rsp._parse_heredoc_delimiter('<< "UNTERM', 0) is None
    assert rsp._parse_heredoc_delimiter("<<   ", 0) is None


def test_split_shell_segments_quotes_escapes_arith_heredoc_and_grouping() -> None:
    cmd = (
        "echo 'a;b' \"c\\nd\" \\; $(( (1+2) )) # comment\n"
        "cat <<'END'\n"
        "git push inside heredoc\n"
        "END\n"
        "cat <<-TABS\n"
        "\t\tTABS\n"
        "( git status ) && { echo ok; } || echo fail & true\n"
        "cat <<< 'hi'\n"
        "echo a >file 2>&1\n"
        "if (( 1 + 1 )); then echo yes; fi\n"
        "fn() { echo hi; }\n"
    )
    segs = rsp.split_shell_segments(cmd)
    assert any("echo 'a;b'" in s for s in segs)
    assert any("git status" in s for s in segs)
    assert not any("git push inside heredoc" in s for s in segs)
    # Unterminated heredoc consumes to EOF cleanly.
    assert rsp.split_shell_segments("cat <<EOF\nline1\nline2") == ["cat <<EOF"]


def test_parse_git_invocation_env_command_flags_and_skip_checks() -> None:
    assert rsp._tokenize_segment("unterminated 'quote") == ["unterminated", "'quote"]
    assert rsp.parse_git_invocation("FOO=1 command git -C /repo push origin") == (
        {"FOO": "1"},
        "push",
        ["origin"],
    )
    assert rsp.parse_git_invocation("command -v git") is None
    assert rsp.parse_git_invocation("command -p -- git status") == ({}, "status", [])
    assert rsp.parse_git_invocation("env -i -u FOO -- BAR=1 git commit -m hi") == (
        {"BAR": "1"},
        "commit",
        ["-m", "hi"],
    )
    assert rsp.parse_git_invocation("env -i -u FOO BAR=1 -- git commit -m hi") == (
        {"BAR": "1"},
        "commit",
        ["-m", "hi"],
    )
    assert rsp.parse_git_invocation("env -i") is None
    assert rsp.parse_git_invocation("git --version") is None
    assert rsp.parse_git_invocation("git --no-pager") is None
    assert rsp.parse_git_invocation("echo hello") is None
    assert rsp.parse_git_invocation("   ") is None
    assert rsp.parse_git_invocation("env") is None
    assert rsp.resolve_segment_executable("FOO=1 command -- /mnt/c/app.exe arg") == (
        {"FOO": "1"},
        "/mnt/c/app.exe",
        ["arg"],
    )
    assert rsp.resolve_segment_executable(
        'FOO="a\nb" "/mnt/c/Program Files/app.exe" "unclosed'
    ) == (
        {"FOO": "a\nb"},
        "/mnt/c/Program Files/app.exe",
        ['"unclosed'],
    )

    assert (
        rsp.has_skip_flag(
            ["-m", "--dry-run", "--", "--dry-run"],
            skip_flags=frozenset({"--dry-run"}),
            value_opts=frozenset({"-m"}),
        )
        is False
    )
    assert rsp.has_skip_flag(["--dry-run"], skip_flags=frozenset({"--dry-run"})) is True

    with mock.patch.dict(os.environ, {"STEPCOVNET_SKIP_BLIND_AUDIT_HOOK": "1"}):
        assert rsp.needs_blind_audit_for_push("git push origin main") is False
    with mock.patch.dict(os.environ, {"STEPCOVNET_SKIP_BLIND_AUDIT_HOOK": ""}):
        assert (
            rsp.needs_blind_audit_for_push(
                "STEPCOVNET_SKIP_BLIND_AUDIT_HOOK=1 git push origin main"
            )
            is False
        )
        assert rsp.needs_blind_audit_for_push("git push --dry-run") is False
        assert rsp.needs_blind_audit_for_push("git push origin main") is True
        assert rsp.needs_blind_audit_for_push("echo hi") is False

    assert rsp.is_git_commit_like_command("echo hi && git status") is False
    assert rsp.is_git_commit_like_command("git commit --dry-run") is False
    assert rsp.is_git_commit_like_command("git commit -m 'x'") is True
