from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

from tools.ci import audit_commit_msg

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def test_strip_git_commit_comments_handles_templates_scissors_and_col0_nums() -> None:
    raw = (
        "feat(stage2): patch-16 lookahead\n"
        "#155 accidental numeric line\n"
        "# Please enter the commit message for your changes.\n"
        "#\n"
        "#- comment divider\n"
        "#\tindented comment\n"
        "# ------------------------ >8 ------------------------\n"
        "diff --git a/x.py b/x.py\n"
        "+#999 inside diff must be ignored\n"
    )
    cleaned = audit_commit_msg.strip_git_commit_comments(raw)
    assert cleaned == "feat(stage2): patch-16 lookahead\n#155 accidental numeric line"


@pytest.mark.parametrize(
    "msg",
    [
        "fix(generator/media): strip primary artist prefix and fall back to #TITLE",
        "fix(generator): invert #BPMS and apply #STOPS/#DELAYS in #BGCHANGES sync",
        "feat(generator): enforce strictly increasing pack #METER and #OFFSET",
        "configs: add Wave-19 FULL #14A+#14B+#14C configs",
        "fix(stage2): address findings 2 and 4 from board msg 155 (patch-16, top-1)",
        "fix(data): supersede legacy sheet tracker (Closes #16, Closes PR #17, Closes PR#18)",
        "fix(data): Closed #16 and Resolves #17; Resolved #18",
        "fix(ci): Fixes #16, #17 and Fixed #18/#19",
        "docs: Refs #16 and Ref: #17",
        "docs: link Issue #16 and Issues #16, #17, and #18",
        "ci: align GitHub #16, GitHub PR #17, and GitHub Pull Request #18",
        "ci: track GH #16, GH PR#17, and Dependabot alerts #18",
        "build(web): upgrade dev deps for Dependabot PRs #36-#38 and Node 26.15.1",
        "Resolves Dependabot PRs #36, #37, and #38 on /web:",
        "fix(tools): escape hyphen in rsi_hook diff regex (CodeQL #4)",
        "fix(agent): replace regexes with shlex parsing to close CodeQL py/redos #51",
        "Merge pull request #42 from cpuguy96/fix-hook",
        "docs: reference https://github.com/cpuguy96/StepCOVNet/issues/16 and https://example.com/a#123",
        "docs: cross-repo cpuguy96/StepCOVNet#16, expr#16, and markdown ##12",
    ],
)
def test_find_disallowed_github_refs_allows_legitimate_references(msg: str) -> None:
    assert audit_commit_msg.find_disallowed_github_refs(msg) == []


@pytest.mark.parametrize(
    ("msg", "expected"),
    [
        ("feat(itgpt): PR #16 Moonshot #14A spectral front-end", ["PR #16"]),
        ("feat(itgpt): PR#16 spectral front-end", ["PR#16"]),
        ("fix(stage2): pr #16 lookahead guard", ["pr #16"]),
        ("fix(stage2): extract grid_drop_aug, fix #155 P1/P2 findings", ["#155"]),
        ("fix(stage2): true kept_idx and #143 audit fixes", ["#143"]),
        (
            "feat(stage2): add Phase 3 #12 grid-drop and #13 jump-context",
            ["#12", "#13"],
        ),
        ("fix: close audit findings #2, #5, #8, #9", ["#2", "#5", "#8", "#9"]),
        ("docs: log EXP-1 (PR #15-#17)", ["PR #15", "#17"]),
        ("Implement Tier-C Pivot #3 and Moonshot #2 (#16)", ["#3", "#2", "#16"]),
        ("docs(research): log Stage-1 #1 E2E bottleneck", ["#1"]),
        ("Closes #16 and unrelated #99 plus duplicate #99", ["#99"]),
        ("feat: repeat PR #16 and PR #16 again", ["PR #16"]),
    ],
)
def test_find_disallowed_github_refs_blocks_internal_autolinks(
    msg: str, expected: list[str]
) -> None:
    assert audit_commit_msg.find_disallowed_github_refs(msg) == expected


def test_extract_git_commit_messages_and_check_commit_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert audit_commit_msg.extract_git_commit_messages("echo 'PR #16'") == []
    assert audit_commit_msg.extract_git_commit_messages("git status -s") == []
    assert (
        audit_commit_msg.extract_git_commit_messages(
            'git commit --dry-run -m "feat: PR #16"'
        )
        == []
    )
    assert (
        audit_commit_msg.extract_git_commit_messages(
            'STEPCOVNET_ALLOW_GH_REF=1 git commit -m "feat: PR #16"'
        )
        == []
    )

    msgs = audit_commit_msg.extract_git_commit_messages(
        'git add a.py && git commit -s --author "Dev <d@e>" '
        '-m "title PR #16" --message "body #155" --message="extra #2" '
        '-minline#4 -am "all #5" -aminline#6 -- file#99'
    )
    assert msgs == [
        "title PR #16",
        "body #155",
        "extra #2",
        "inline#4",
        "all #5",
        "inline#6",
    ]

    # Exercise -s (--signoff) on git commit vs -s <strategy> on git merge.
    assert audit_commit_msg.extract_git_commit_messages(
        'git commit -s -m "feat(stage2): PR #16 lookahead"'
    ) == ["feat(stage2): PR #16 lookahead"]
    assert (
        audit_commit_msg.extract_git_commit_messages(
            'git commit -s --dry-run -m "feat: PR #16"'
        )
        == []
    )
    assert audit_commit_msg.extract_git_commit_messages(
        'git merge -s ort -m "Merge PR #16 into master"'
    ) == ["Merge PR #16 into master"]

    # Exercise trailing -m / -am without a following token and non-m short flags.
    assert (
        audit_commit_msg.extract_git_commit_messages(
            "git commit -a -s --amend; git commit -m; git commit -am"
        )
        == []
    )

    deny = audit_commit_msg.check_commit_command(
        'git commit -m "feat: PR #16" -m "repeat PR #16 and #155"'
    )
    assert deny["decision"] == "deny"
    assert "[RSI-HOOK:COMMIT-NO-FAKE-GH-REF]" in deny["reason"]
    assert "'PR #16'" in deny["reason"]
    assert "'#155'" in deny["reason"]

    allow = audit_commit_msg.check_commit_command(
        'git commit -m "feat(stage2): patch-16 lookahead (Closes #16)"'
    )
    assert allow == {"decision": "allow"}

    monkeypatch.setenv(audit_commit_msg.ALLOW_ENV_VAR, "1")
    assert audit_commit_msg.extract_git_commit_messages('git commit -m "PR #16"') == []
    assert audit_commit_msg.check_commit_command('git commit -m "PR #16"') == {
        "decision": "allow"
    }


def test_main_cli_modes_and_override(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    msg_file = tmp_path / "COMMIT_EDITMSG"
    msg_file.write_text("feat(stage2): PR #16 lookahead\n", encoding="utf-8")

    assert audit_commit_msg.main(["--text", "feat(stage2): patch-16 lookahead"]) == 0
    assert audit_commit_msg.main(["--text", "feat(stage2): PR #16 lookahead"]) == 1
    assert "[RSI-HOOK:COMMIT-NO-FAKE-GH-REF]" in capsys.readouterr().err

    assert audit_commit_msg.main([str(msg_file)]) == 1
    assert "'PR #16'" in capsys.readouterr().err

    msg_file.write_text("fix(data): drop old sheet (Closes #16)\n", encoding="utf-8")
    assert audit_commit_msg.main([str(msg_file)]) == 0

    with pytest.raises(SystemExit) as exc_info:
        audit_commit_msg.main([])
    assert exc_info.value.code == 2

    monkeypatch.setenv(audit_commit_msg.ALLOW_ENV_VAR, "1")
    assert audit_commit_msg.main(["--text", "feat: PR #16"]) == 0


def test_unmocked_cli_script_and_real_git_commit_msg_hook(
    tmp_path: pathlib.Path,
) -> None:
    hook_src = _REPO_ROOT / "scripts" / "git_hooks" / "commit-msg"
    script_src = _REPO_ROOT / "scripts" / "audit_commit_msg.py"
    assert hook_src.is_file()
    if os.name != "nt":
        assert os.access(hook_src, os.X_OK)

    # Unmocked CLI entrypoint check.
    cli_bad = subprocess.run(
        [sys.executable, str(script_src), "--text", "feat(stage2): PR #16"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_bad.returncode == 1
    assert "[RSI-HOOK:COMMIT-NO-FAKE-GH-REF]" in cli_bad.stderr

    # Real temp git repository executing the tracked commit-msg hook directly
    # via core.hooksPath (no symlinks required; portable across WSL/Linux/Windows).
    repo = tmp_path / "repo"
    repo.mkdir()
    hooks_dir = _REPO_ROOT / "scripts" / "git_hooks"

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("GIT_") and k != audit_commit_msg.ALLOW_ENV_VAR
    }
    subprocess.run(["git", "init"], cwd=repo, env=env, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test User"], cwd=repo, env=env, check=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        env=env,
        check=True,
    )
    subprocess.run(
        ["git", "config", "core.hooksPath", str(hooks_dir)],
        cwd=repo,
        env=env,
        check=True,
    )

    sample = repo / "hello.txt"
    sample.write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.txt"], cwd=repo, env=env, check=True)

    blocked = subprocess.run(
        ["git", "commit", "-m", "feat(stage2): PR #16 lookahead for #155"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked.returncode != 0
    assert "[RSI-HOOK:COMMIT-NO-FAKE-GH-REF]" in blocked.stderr

    allowed = subprocess.run(
        ["git", "commit", "-m", "feat(stage2): patch-16 lookahead for board msg 155"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert allowed.returncode == 0, allowed.stderr

    sample.write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.txt"], cwd=repo, env=env, check=True)
    explicit_gh = subprocess.run(
        ["git", "commit", "-m", "fix(data): supersede sheet tracker (Closes #16)"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert explicit_gh.returncode == 0, explicit_gh.stderr

    sample.write_text("v3\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.txt"], cwd=repo, env=env, check=True)
    override_env = {**env, audit_commit_msg.ALLOW_ENV_VAR: "1"}
    overridden = subprocess.run(
        ["git", "commit", "-m", "chore: manual override PR #16"],
        cwd=repo,
        env=override_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert overridden.returncode == 0, overridden.stderr
