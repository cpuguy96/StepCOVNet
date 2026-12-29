from __future__ import annotations

import datetime
import os
import pathlib
import subprocess
import tempfile
from unittest import mock

from tools.campaign import (
    campaign_git_state,
    campaign_ratchet_io,
    campaign_ratchet_meta,
    campaign_ratchet_spec,
)

_AUTHOR_NAME = "Test Dev"
_AUTHOR_EMAIL = "dev@example.com"
_GIT_SCRUB_ENV_KEYS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


def _git(
    cwd: pathlib.Path,
    *args: str,
    author_ts: int | None = None,
    committer_ts: int | None = None,
) -> str:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_SCRUB_ENV_KEYS}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_AUTHOR_NAME"] = _AUTHOR_NAME
    env["GIT_AUTHOR_EMAIL"] = _AUTHOR_EMAIL
    env["GIT_COMMITTER_NAME"] = _AUTHOR_NAME
    env["GIT_COMMITTER_EMAIL"] = _AUTHOR_EMAIL
    if author_ts is not None:
        env["GIT_AUTHOR_DATE"] = f"{author_ts} +0000"
    if committer_ts is not None:
        env["GIT_COMMITTER_DATE"] = f"{committer_ts} +0000"
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout.strip()


def _init_repo_with_origin(tmp: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    origin = tmp / "origin.git"
    local = tmp / "local"
    other = tmp / "other"
    _git(tmp, "init", "--bare", str(origin))
    _git(tmp, "clone", str(origin), str(local))
    _git(local, "checkout", "-B", "master")
    (local / "base.txt").write_text("v0\n", encoding="utf-8")
    _git(local, "add", "base.txt")
    _git(
        local,
        "commit",
        "-m",
        "init: base commit",
        author_ts=1_700_000_000,
        committer_ts=1_700_000_000,
    )
    _git(local, "push", "-u", "origin", "master")
    _git(tmp, "clone", str(origin), str(other))
    _git(other, "checkout", "master")
    return local, other


def test_probe_git_state_real_repos_false_positive_and_true_positive() -> None:
    """Verify superseded commits clear overdue warnings while real unpushed ones fire."""
    now_utc = datetime.datetime.fromtimestamp(1_700_007_200, tz=datetime.UTC)
    spec = campaign_ratchet_spec.resolve_harness_spec()

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = pathlib.Path(tmp_s)
        local, other = _init_repo_with_origin(tmp)

        # 1. Clean repo synced with origin/master -> 0 ahead (even with polluted GIT_DIR).
        with mock.patch.dict(
            os.environ, {"GIT_DIR": str(tmp / "nonexistent.git")}, clear=False
        ):
            clean = campaign_git_state.probe_git_state(local, now_utc=now_utc)
        assert clean == {
            "upstream": "origin/master",
            "commits_ahead": 0,
            "hours_since_push": 0.0,
            "raw_commits_ahead": 0,
            "superseded_commits_ahead": 0,
        }

        # 2. Genuinely unpushed local commit (2h old) -> MUST fire git_push_overdue.
        (local / "feature.py").write_text("x = 1\n", encoding="utf-8")
        _git(local, "add", "feature.py")
        _git(
            local,
            "commit",
            "-m",
            "feat: real unpushed change",
            author_ts=1_700_000_000,
            committer_ts=1_700_000_000,
        )
        unpushed = campaign_git_state.probe_git_state(local, now_utc=now_utc)
        assert unpushed == {
            "upstream": "origin/master",
            "commits_ahead": 1,
            "hours_since_push": 2.0,
            "raw_commits_ahead": 1,
            "superseded_commits_ahead": 0,
        }
        meta_warn = campaign_ratchet_meta.audit_meta_invariants(
            spec=spec,
            axes=(),
            e2e_grouped={},
            burn=None,
            pareto_diff=None,
            owners={},
            git_state=unpushed,
            now_utc=now_utc,
            noise_tol=0.001,
        )
        assert any(w["code"] == "git_push_overdue" for w in meta_warn["meta_warnings"])

        # 3. Exact cherry-pick landed on origin/master (after another commit) -> superseded!
        (other / "other.txt").write_text("parallel\n", encoding="utf-8")
        _git(other, "add", "other.txt")
        _git(
            other,
            "commit",
            "-m",
            "chore: parallel commit",
            author_ts=1_700_000_500,
            committer_ts=1_700_000_500,
        )
        (other / "feature.py").write_text("x = 1\n", encoding="utf-8")
        _git(other, "add", "feature.py")
        _git(
            other,
            "commit",
            "-m",
            "feat: real unpushed change",
            author_ts=1_700_000_000,
            committer_ts=1_700_000_600,
        )
        _git(other, "push", "origin", "master")
        _git(local, "fetch", "origin")

        cherry_state = campaign_git_state.probe_git_state(local, now_utc=now_utc)
        assert cherry_state == {
            "upstream": "origin/master",
            "commits_ahead": 0,
            "hours_since_push": 0.0,
            "raw_commits_ahead": 1,
            "superseded_commits_ahead": 1,
        }
        meta_ok = campaign_ratchet_meta.audit_meta_invariants(
            spec=spec,
            axes=(),
            e2e_grouped={},
            burn=None,
            pareto_diff=None,
            owners={},
            git_state=cherry_state,
            now_utc=now_utc,
            noise_tol=0.001,
        )
        assert not any(
            w["code"] == "git_push_overdue" for w in meta_ok["meta_warnings"]
        )


def test_probe_git_state_rebased_amended_vs_real_unpushed_divergence() -> None:
    """Distinguish upstream doc-amended rebase from real code/local/dropped diffs."""
    now_utc = datetime.datetime.fromtimestamp(1_700_010_800, tz=datetime.UTC)

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = pathlib.Path(tmp_s)
        local, other = _init_repo_with_origin(tmp)

        # Local commits A (code + doc) at t=1_700_000_100.
        (local / "mod.py").write_text("val = 1\n", encoding="utf-8")
        (local / "EXP.md").write_text("draft\n", encoding="utf-8")
        _git(local, "add", "mod.py", "EXP.md")
        _git(
            local,
            "commit",
            "-m",
            "fix(stage2): rebased with extra index files",
            author_ts=1_700_000_100,
            committer_ts=1_700_000_100,
        )

        # Upstream lands a different commit, then an amended version of A that
        # keeps identical code hunk in mod.py while updating EXP.md + adding INDEX.md.
        (other / "side.txt").write_text("side\n", encoding="utf-8")
        _git(other, "add", "side.txt")
        _git(
            other,
            "commit",
            "-m",
            "chore: intervening upstream commit",
            author_ts=1_700_000_200,
            committer_ts=1_700_000_200,
        )
        (other / "mod.py").write_text("val = 1\n", encoding="utf-8")
        (other / "EXP.md").write_text("draft\nfinalized\n", encoding="utf-8")
        (other / "INDEX.md").write_text("synced\n", encoding="utf-8")
        _git(other, "add", "mod.py", "EXP.md", "INDEX.md")
        _git(
            other,
            "commit",
            "-m",
            "fix(stage2): rebased with extra index files",
            author_ts=1_700_000_100,
            committer_ts=1_700_000_900,
        )
        _git(other, "push", "origin", "master")
        _git(local, "fetch", "origin")

        rebased = campaign_git_state.probe_git_state(local, now_utc=now_utc)
        assert rebased == {
            "upstream": "origin/master",
            "commits_ahead": 0,
            "hours_since_push": 0.0,
            "raw_commits_ahead": 1,
            "superseded_commits_ahead": 1,
        }

        # Adding a genuinely new unpushed commit on top of the superseded commit
        # MUST report commits_ahead=1 with age measured from the NEW commit only.
        (local / "new_work.py").write_text("fresh = True\n", encoding="utf-8")
        _git(local, "add", "new_work.py")
        _git(
            local,
            "commit",
            "-m",
            "feat: brand new local work",
            author_ts=1_700_009_000,
            committer_ts=1_700_009_000,
        )
        mixed = campaign_git_state.probe_git_state(local, now_utc=now_utc)
        assert mixed == {
            "upstream": "origin/master",
            "commits_ahead": 1,
            "hours_since_push": 0.5,
            "raw_commits_ahead": 2,
            "superseded_commits_ahead": 1,
        }

    # Verify doc-only commit amended on upstream is also superseded cleanly.
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = pathlib.Path(tmp_s)
        local, other = _init_repo_with_origin(tmp)
        (local / "NOTES.md").write_text("v1\n", encoding="utf-8")
        _git(local, "add", "NOTES.md")
        _git(
            local,
            "commit",
            "-m",
            "docs: update notes",
            author_ts=1_700_001_000,
            committer_ts=1_700_001_000,
        )
        (other / "NOTES.md").write_text("v1\nindex synced\n", encoding="utf-8")
        _git(other, "add", "NOTES.md")
        _git(
            other,
            "commit",
            "-m",
            "docs: update notes",
            author_ts=1_700_001_000,
            committer_ts=1_700_001_500,
        )
        _git(other, "push", "origin", "master")
        _git(local, "fetch", "origin")
        docs_only = campaign_git_state.probe_git_state(local, now_utc=now_utc)
        assert docs_only == {
            "upstream": "origin/master",
            "commits_ahead": 0,
            "hours_since_push": 0.0,
            "raw_commits_ahead": 1,
            "superseded_commits_ahead": 1,
        }

    # Verify code hunk divergence on newer upstream commit (e.g. parallel worktree
    # rebased an older un-amended ancestor lacking local's bugfix) is NEVER suppressed!
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = pathlib.Path(tmp_s)
        local, other = _init_repo_with_origin(tmp)
        (local / "a.py").write_text("val = 'local_bugfix'\n", encoding="utf-8")
        _git(local, "add", "a.py")
        _git(
            local,
            "commit",
            "-m",
            "fix: critical bug",
            author_ts=1_700_001_000,
            committer_ts=1_700_001_100,
        )
        (other / "a.py").write_text("val = 'old_unfixed'\n", encoding="utf-8")
        _git(other, "add", "a.py")
        _git(
            other,
            "commit",
            "-m",
            "fix: critical bug",
            author_ts=1_700_001_000,
            committer_ts=1_700_001_900,
        )
        _git(other, "push", "origin", "master")
        _git(local, "fetch", "origin")
        code_diff = campaign_git_state.probe_git_state(local, now_utc=now_utc)
        assert code_diff is not None
        assert code_diff["commits_ahead"] == 1
        assert code_diff["superseded_commits_ahead"] == 0

    # Verify local post-push --amend (local committer_ts > upstream committer_ts)
    # and upstream missing a local file are NEVER suppressed.
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = pathlib.Path(tmp_s)
        local, other = _init_repo_with_origin(tmp)
        (other / "a.py").write_text("v1\n", encoding="utf-8")
        _git(other, "add", "a.py")
        _git(
            other,
            "commit",
            "-m",
            "fix: same subject local amend",
            author_ts=1_700_001_000,
            committer_ts=1_700_001_000,
        )
        _git(other, "push", "origin", "master")
        _git(local, "fetch", "origin")
        (local / "a.py").write_text("v2_unpushed_local_amend\n", encoding="utf-8")
        _git(local, "add", "a.py")
        _git(
            local,
            "commit",
            "-m",
            "fix: same subject local amend",
            author_ts=1_700_001_000,
            committer_ts=1_700_002_000,
        )
        local_amend = campaign_git_state.probe_git_state(local, now_utc=now_utc)
        assert local_amend is not None
        assert local_amend["commits_ahead"] == 1
        assert local_amend["superseded_commits_ahead"] == 0

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = pathlib.Path(tmp_s)
        local, other = _init_repo_with_origin(tmp)
        (local / "keep.py").write_text("1\n", encoding="utf-8")
        (local / "dropped.py").write_text("2\n", encoding="utf-8")
        _git(local, "add", "keep.py", "dropped.py")
        _git(
            local,
            "commit",
            "-m",
            "fix: dropped file must stay unpushed",
            author_ts=1_700_001_000,
            committer_ts=1_700_001_000,
        )
        (other / "keep.py").write_text("1\n", encoding="utf-8")
        _git(other, "add", "keep.py")
        _git(
            other,
            "commit",
            "-m",
            "fix: dropped file must stay unpushed",
            author_ts=1_700_001_000,
            committer_ts=1_700_001_500,
        )
        _git(other, "push", "origin", "master")
        _git(local, "fetch", "origin")
        dropped = campaign_git_state.probe_git_state(local, now_utc=now_utc)
        assert dropped is not None
        assert dropped["commits_ahead"] == 1
        assert dropped["superseded_commits_ahead"] == 0


def test_probe_git_state_edge_and_error_branches() -> None:
    """Cover helper parsing, min-ts age, 1-to-1 matching, and git error branches."""
    sep = "\x1f"
    root = pathlib.Path("/tmp")

    # _parse_commit_lines skips blanks, malformed lines, and empty SHAs.
    parsed = campaign_git_state._parse_commit_lines(
        f"\nshort_line\n{sep}a@b{sep}1{sep}2{sep}subj\n"
        f"abc123{sep}A@B{sep}bad_at{sep}bad_ct{sep}hello\n"
    )
    assert len(parsed) == 1
    assert parsed[0].sha == "abc123"
    assert parsed[0].author_email == "a@b"
    assert parsed[0].author_ts is None
    assert parsed[0].committer_ts is None

    # OSError in subprocess -> None.
    with mock.patch.object(
        campaign_git_state.subprocess,
        "run",
        side_effect=OSError("no git"),
        autospec=True,
    ):
        assert campaign_git_state.probe_git_state(root) is None

    # Upstream missing everywhere -> None.
    with mock.patch.object(
        campaign_git_state.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 1, "", ""),
            subprocess.CompletedProcess([], 1, "", ""),
            subprocess.CompletedProcess([], 1, "", ""),
        ],
        autospec=True,
    ):
        assert campaign_git_state.probe_git_state(root) is None

    # Fallback to origin/master + failing log -> None.
    with mock.patch.object(
        campaign_git_state.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 1, "", ""),
            subprocess.CompletedProcess([], 0, "sha\n", ""),
            subprocess.CompletedProcess([], 1, "", "err"),
        ],
        autospec=True,
    ):
        assert campaign_git_state.probe_git_state(root) is None

    # Unparseable committer_ts on first commit + valid older ts on second -> uses min(valid_ts).
    with mock.patch.object(
        campaign_git_state.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 0, "origin/master\n", ""),
            subprocess.CompletedProcess(
                [],
                0,
                f"sha1{sep}a@b{sep}bad{sep}bad{sep}msg1\n"
                f"sha2{sep}a@b{sep}200{sep}200{sep}msg2\n"
                f"sha3{sep}a@b{sep}100{sep}100{sep}msg3\n",
                "",
            ),
            subprocess.CompletedProcess([], 0, "+ sha1\n+ sha2\n+ sha3\n", ""),
            subprocess.CompletedProcess([], 0, "", ""),
        ],
        autospec=True,
    ):
        pg_min = campaign_ratchet_io.probe_git_state(
            root, now_utc=datetime.datetime.fromtimestamp(3700, tz=datetime.UTC)
        )
        assert pg_min == {
            "upstream": "origin/master",
            "commits_ahead": 3,
            "hours_since_push": 1.0,
            "raw_commits_ahead": 3,
            "superseded_commits_ahead": 0,
        }

    # All unpushed commits having unparseable committer_ts -> hours_since_push=None.
    with mock.patch.object(
        campaign_git_state.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 0, "origin/master\n", ""),
            subprocess.CompletedProcess(
                [], 0, f"sha1{sep}a@b{sep}bad{sep}bad{sep}msg\n", ""
            ),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "", ""),
        ],
        autospec=True,
    ):
        pg_none = campaign_git_state.probe_git_state(root)
        assert pg_none is not None and pg_none["hours_since_push"] is None

    # _paths_patch_id edge branches (diff-tree fails, patch-id fails/empty).
    with mock.patch.object(
        campaign_git_state.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 1, "", ""),
            subprocess.CompletedProcess([], 0, "diff --git a/x b/x\n", ""),
            subprocess.CompletedProcess([], 1, "", ""),
            subprocess.CompletedProcess([], 0, "diff --git a/x b/x\n", ""),
            subprocess.CompletedProcess([], 0, "   \n", ""),
            subprocess.CompletedProcess([], 1, "", ""),
        ],
        autospec=True,
    ):
        assert campaign_git_state._paths_patch_id(root, "abc", ["x.py"]) is None
        assert campaign_git_state._paths_patch_id(root, "abc", ["x.py"]) is None
        assert campaign_git_state._paths_patch_id(root, "abc", ["x.py"]) is None
        assert (
            campaign_git_state._non_doc_patches_match(
                root, "abc", "def", frozenset({"x.py"})
            )
            is False
        )

    # 1-to-1 upstream consumption + upstream file cache + bad upstream/local ts + empty files.
    ahead_out = "\n".join(
        [
            f"c_bad{sep}a@b{sep}bad{sep}100{sep}msg",
            f"c_empty{sep}a@b{sep}100{sep}100{sep}msg",
            f"c_ok1{sep}a@b{sep}100{sep}100{sep}msg",
            f"c_ok2{sep}a@b{sep}100{sep}100{sep}msg",
            f"c_ok3{sep}a@b{sep}100{sep}100{sep}msg",
        ]
    )
    up_out = "\n".join(
        [
            f"u_bad{sep}a@b{sep}bad{sep}bad{sep}msg",
            f"u_good1{sep}a@b{sep}100{sep}200{sep}msg",
            f"u_good2{sep}a@b{sep}100{sep}300{sep}msg",
        ]
    )
    with mock.patch.object(
        campaign_git_state.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 0, "origin/master\n", ""),
            subprocess.CompletedProcess([], 0, ahead_out + "\n", ""),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, up_out + "\n", ""),
            # c_empty -> empty files
            subprocess.CompletedProcess([], 0, "", ""),
            # c_ok1 -> docs/a.md (matches u_good1, consumes u_good1)
            subprocess.CompletedProcess([], 0, "docs/a.md\n", ""),
            subprocess.CompletedProcess([], 0, "docs/a.md\n", ""),
            # c_ok2 -> docs/a.md (u_good1 consumed; matches u_good2, consumes u_good2)
            subprocess.CompletedProcess([], 0, "docs/a.md\n", ""),
            subprocess.CompletedProcess([], 0, "docs/a.md\n", ""),
            # c_ok3 -> no unconsumed upstream candidates left!
        ],
        autospec=True,
    ):
        pg_one_to_one = campaign_git_state.probe_git_state(
            root,
            now_utc=datetime.datetime.fromtimestamp(3700, tz=datetime.UTC),
        )
        assert pg_one_to_one == {
            "upstream": "origin/master",
            "commits_ahead": 3,
            "hours_since_push": 1.0,
            "raw_commits_ahead": 5,
            "superseded_commits_ahead": 2,
        }

    # Upstream file cache hit when first local commit fails patch match against u_good
    # and second local commit succeeds against the same u_good.
    ahead_cache = "\n".join(
        [
            f"c_miss{sep}a@b{sep}100{sep}100{sep}msg",
            f"c_hit{sep}a@b{sep}100{sep}100{sep}msg",
        ]
    )
    with mock.patch.object(
        campaign_git_state.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 0, "origin/master\n", ""),
            subprocess.CompletedProcess([], 0, ahead_cache + "\n", ""),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess(
                [], 0, f"u_shared{sep}a@b{sep}100{sep}200{sep}msg\n", ""
            ),
            # c_miss -> other.py (not in u_shared's docs/a.md; caches u_shared)
            subprocess.CompletedProcess([], 0, "other.py\n", ""),
            subprocess.CompletedProcess([], 0, "docs/a.md\n", ""),
            # c_hit -> docs/a.md (hits u_shared cache!)
            subprocess.CompletedProcess([], 0, "docs/a.md\n", ""),
        ],
        autospec=True,
    ):
        pg_cached = campaign_git_state.probe_git_state(
            root,
            now_utc=datetime.datetime.fromtimestamp(3700, tz=datetime.UTC),
        )
        assert pg_cached == {
            "upstream": "origin/master",
            "commits_ahead": 1,
            "hours_since_push": 1.0,
            "raw_commits_ahead": 2,
            "superseded_commits_ahead": 1,
        }
