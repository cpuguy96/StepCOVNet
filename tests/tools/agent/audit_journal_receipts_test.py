import pathlib
import subprocess
import tempfile

from tools.agent import audit_journal_receipts


def _init_git_repo(root: pathlib.Path, gitignore: str) -> None:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text(gitignore, encoding="utf-8")


def test_find_gitignored_paths_non_git_and_empty() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        assert audit_journal_receipts.find_gitignored_paths(root, []) == frozenset()
        assert (
            audit_journal_receipts.find_gitignored_paths(root, ["src/a.py"])
            == frozenset()
        )


def test_validate_recent_journal_receipts_flags_gitignored_artifacts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        _init_git_repo(root, ".agents/skills/*/evals/\n")

        tracked = root / "src" / "real.py"
        tracked.parent.mkdir(parents=True)
        tracked.write_text("# tracked\n", encoding="utf-8")

        eval_suite = root / ".agents" / "skills" / "demo" / "evals" / "suite.json"
        eval_suite.parent.mkdir(parents=True)
        eval_suite.write_text("{}\n", encoding="utf-8")

        jrn_dir = root / "docs" / "agents" / "journal" / "2026-12-22"
        jrn_dir.mkdir(parents=True)
        (jrn_dir / "JRN-20261222-01.md").write_text(
            "| **Root cause** | Validator gate only checked disk existence and missed gitignored paths in CI checkouts. |\n"
            "| **Artifact** | `src/real.py`, `.agents/skills/demo/evals/suite.json`, "
            "[real](../../../../src/real.py), "
            "[ignored](../../../../.agents/skills/demo/evals/suite.json) |\n",
            encoding="utf-8",
        )

        errs = audit_journal_receipts.validate_recent_journal_receipts(root)
        assert len(errs) == 2, errs
        assert any(
            "gitignored `**Artifact**` path `.agents/skills/demo/evals/suite.json`"
            in err
            for err in errs
        ), errs
        assert any(
            "gitignored `**Artifact**` link `../../../../.agents/skills/demo/evals/suite.json`"
            in err
            for err in errs
        ), errs


def test_validate_recent_journal_receipts_allows_tracked_paths_in_git_repo() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        _init_git_repo(root, ".agents/skills/*/evals/\n")

        tracked = root / "src" / "real.py"
        tracked.parent.mkdir(parents=True)
        tracked.write_text("# tracked\n", encoding="utf-8")

        jrn_dir = root / "docs" / "agents" / "journal" / "2026-12-22"
        jrn_dir.mkdir(parents=True)
        (jrn_dir / "JRN-20261222-02.md").write_text(
            "| **Root cause** | Validator gate checks tracked artifact paths against gitignore rules locally before push. |\n"
            "| **Artifact** | `src/real.py`, [real](../../../../src/real.py) |\n",
            encoding="utf-8",
        )

        assert audit_journal_receipts.validate_recent_journal_receipts(root) == []
