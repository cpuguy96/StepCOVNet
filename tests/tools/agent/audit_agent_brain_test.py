from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile
import unittest
from unittest import mock

from tools.agent import audit_agent_brain as brain


class ParseFrontmatterTest(unittest.TestCase):
    def test_parses_quoted_globs(self) -> None:
        text = (
            "---\n"
            "description: Lint for Python\n"
            'globs: "**/*.py"\n'
            "trigger: glob\n"
            "---\n"
            "# body\n"
        )
        meta = brain._parse_frontmatter(text)
        self.assertEqual(meta["globs"], "**/*.py")
        self.assertEqual(meta["trigger"], "glob")

    def test_parses_multiline_folded_description(self) -> None:
        text = (
            "---\n"
            "name: autoresearch\n"
            "description: >-\n"
            "  One-prompt research loop.\n"
            "  Stops on deadline.\n"
            "---\n"
        )
        meta = brain._parse_frontmatter(text)
        self.assertEqual(meta["name"], "autoresearch")
        self.assertEqual(
            meta["description"], "One-prompt research loop. Stops on deadline."
        )

    def test_strips_bom(self) -> None:
        text = "\ufeff---\ndescription: Env\ntrigger: model_decision\n---\n"
        meta = brain._parse_frontmatter(text)
        self.assertEqual(meta["description"], "Env")
        self.assertEqual(meta["trigger"], "model_decision")

    def test_returns_empty_when_missing_frontmatter(self) -> None:
        self.assertEqual(brain._parse_frontmatter("# no yaml\n"), {})


class LinkAndHygieneTest(unittest.TestCase):
    def test_broken_relative_links_ignores_code_urls_and_anchors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            target = docs / "guide.md"
            target.write_text("# Guide\n", encoding="utf-8")
            src = root / "AGENTS.md"
            text = (
                "[ok](docs/guide.md#section)\n"
                "[url](https://example.com/missing.md)\n"
                "[anchor](#top)\n"
                "`[inline](missing_in_code.md)`\n"
                "```\n[fenced](also_ignored.md)\n```\n"
                "[bad](docs/nope.md)\n"
            )
            self.assertEqual(
                brain._broken_relative_links(src, text, root), ["docs/nope.md"]
            )

    def test_hygiene_violations_flags_mdc_cursor_and_abs_paths(self) -> None:
        win_prefix = "C:\\" + "Users\\"
        wsl_prefix = "/mnt/" + "c/Users/"
        lockin_tok = "antigravity"
        text = (
            f"see old.mdc, .cursor/rules, {win_prefix}alice, {wsl_prefix}bob, "
            f"{lockin_tok}, /home/{lockin_tok}, run_workflow"
        )
        hits = brain._hygiene_violations(text)
        self.assertEqual(
            hits,
            sorted(
                [
                    ".cursor/",
                    wsl_prefix,
                    f"/home/{lockin_tok}",
                    win_prefix,
                    lockin_tok,
                    "old.mdc",
                    "run_workflow",
                ]
            ),
        )


class FormatDiskInventoryTest(unittest.TestCase):
    def test_lists_always_model_decision_and_scoped_rules(self) -> None:
        rules = [
            {
                "file": "core.md",
                "trigger": "always_on",
                "always_apply": "true",
                "globs": "",
                "description": "Core",
            },
            {
                "file": "git.md",
                "trigger": "model_decision",
                "always_apply": "false",
                "globs": "",
                "description": "Git rules",
            },
            {
                "file": "py.md",
                "trigger": "glob",
                "always_apply": "false",
                "globs": "**/*.py",
                "description": "Python",
            },
        ]
        skills = [{"dir": "demo-skill", "name": "demo-skill", "description": "Demo"}]
        text = brain.format_disk_inventory(rules, skills)
        self.assertIn("Always-apply (1)", text)
        self.assertIn("Model-decision (1)", text)
        self.assertIn("git.md", text)
        self.assertIn("Scoped (1)", text)
        self.assertIn("demo-skill", text)


class AuditFixtureTest(unittest.TestCase):
    def _write_minimal_repo(self, root: pathlib.Path) -> None:
        rules = root / ".agents" / "rules"
        skills = root / ".agents" / "skills" / "demo-skill"
        docs_agents = root / "docs" / "agents"
        rules.mkdir(parents=True)
        skills.mkdir(parents=True)
        docs_agents.mkdir(parents=True)
        (rules / "git.md").write_text(
            "---\ndescription: Git\ntrigger: model_decision\n---\n",
            encoding="utf-8",
        )
        (skills / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: Demo workflow\n---\n# demo\n",
            encoding="utf-8",
        )
        (docs_agents / "project-layout.md").write_text("# Layout\n", encoding="utf-8")
        (root / "AGENTS.md").write_text(
            "# Router\n[demo](.agents/skills/demo-skill/SKILL.md)\n",
            encoding="utf-8",
        )

    def _patch_repo(
        self, root: pathlib.Path
    ) -> contextlib.AbstractContextManager[object]:
        return mock.patch.multiple(
            brain,
            REPO=root,
            RULES_DIR=root / ".agents" / "rules",
            SKILLS_DIR=root / ".agents" / "skills",
            AGENTS_MD=root / "AGENTS.md",
            CLAUDE_MD=root / "CLAUDE.md",
            PROJECT_LAYOUT=root / "docs" / "agents" / "project-layout.md",
        )

    def test_audit_accepts_paths_synonym_and_checks_claude_md(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_minimal_repo(root)
            (root / ".agents" / "rules" / "py.md").write_text(
                '---\ndescription: Py\ntrigger: glob\npaths: "**/*.py"\n---\n',
                encoding="utf-8",
            )
            (root / "CLAUDE.md").write_text("@AGENTS.md\n", encoding="utf-8")
            with (
                self._patch_repo(root),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                code = brain.audit()
            self.assertEqual(code, 0)
            self.assertIn("Scoped (1)", out.getvalue())

    def test_audit_passes_on_minimal_aligned_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_minimal_repo(root)
            out = io.StringIO()
            with self._patch_repo(root), contextlib.redirect_stdout(out):
                code = brain.audit()
            self.assertEqual(code, 0)
            self.assertIn("Model-decision (1)", out.getvalue())
            self.assertIn("demo-skill", out.getvalue())

    def test_audit_fails_on_invalid_rule_frontmatter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_minimal_repo(root)
            (root / ".agents" / "rules" / "bad.md").write_text(
                "---\ntrigger: glob\n---\n", encoding="utf-8"
            )
            (root / ".agents" / "rules" / "bad_trig.md").write_text(
                "---\ndescription: X\ntrigger: manual\n---\n", encoding="utf-8"
            )
            with (
                self._patch_repo(root),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                code = brain.audit()
            self.assertEqual(code, 1)
            self.assertIn("missing frontmatter description", out.getvalue())
            self.assertIn("requires globs", out.getvalue())
            self.assertIn("trigger must be one of", out.getvalue())

    def test_audit_enforces_always_on_and_agents_md_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_minimal_repo(root)
            rules = root / ".agents" / "rules"
            for idx in range(2):
                (rules / f"extra{idx}.md").write_text(
                    f"---\ndescription: Extra {idx}\ntrigger: always_on\n---\n"
                    + ("line\n" * 15),
                    encoding="utf-8",
                )
            (root / "AGENTS.md").write_text(
                "x" * (brain.MAX_AGENTS_MD_BYTES + 1), encoding="utf-8"
            )
            with (
                self._patch_repo(root),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                code = brain.audit()
            self.assertEqual(code, 1)
            text = out.getvalue()
            self.assertIn("always_on rules exceeds", text)
            self.assertIn("always_on rule exceeds", text)
            self.assertIn("AGENTS.md: exceeds", text)

    def test_audit_enforces_always_on_total_bytes_rule_and_skill_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_minimal_repo(root)
            rules = root / ".agents" / "rules"
            (rules / "rsi.md").write_text(
                "---\ndescription: Rsi\ntrigger: always_on\n---\n"
                + ("x" * (brain.MAX_ALWAYS_ON_TOTAL_BYTES + 10)),
                encoding="utf-8",
            )
            (rules / "big.md").write_text(
                "---\ndescription: Big\ntrigger: model_decision\n---\n"
                + ("y" * (brain.MAX_RULE_BYTES + 10)),
                encoding="utf-8",
            )
            (root / ".agents" / "skills" / "demo-skill" / "SKILL.md").write_text(
                "---\nname: demo-skill\ndescription: Demo\n---\n"
                + ("z" * (brain.MAX_SKILL_ENTRY_BYTES + 10)),
                encoding="utf-8",
            )
            with (
                self._patch_repo(root),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                code = brain.audit()
            self.assertEqual(code, 1)
            text = out.getvalue()
            self.assertIn("always_on rules total size exceeds", text)
            self.assertIn(".agents/rules/big.md: exceeds", text)
            self.assertIn("SKILL.md exceeds", text)

    def test_audit_fails_on_skill_name_mismatch_and_missing_skill_md(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_minimal_repo(root)
            bad_skill = root / ".agents" / "skills" / "wrong-name"
            bad_skill.mkdir()
            (bad_skill / "SKILL.md").write_text(
                "---\nname: other-name\n---\n", encoding="utf-8"
            )
            (root / ".agents" / "skills" / "empty-dir").mkdir()
            with (
                self._patch_repo(root),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                code = brain.audit()
            self.assertEqual(code, 1)
            self.assertIn("!= folder 'wrong-name'", out.getvalue())
            self.assertIn("missing frontmatter description", out.getvalue())
            self.assertIn("empty-dir: missing SKILL.md", out.getvalue())

    def test_audit_enforces_hot_log_size_and_current_phase_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_minimal_repo(root)
            research = root / "docs" / "research"
            research.mkdir(parents=True)
            exp_log = research / "EXPERIMENT_LOG.md"
            disc_log = research / "DISCUSSION_NOTES.md"
            jrn_log = root / "docs" / "agents" / "self-journal.md"
            exp_log.write_text("# Exp\n## Current phase\n- ok\n---\n", encoding="utf-8")
            disc_log.write_text("# Notes\n", encoding="utf-8")
            jrn_log.write_text("# Journal\n", encoding="utf-8")

            with self._patch_repo(root):
                self.assertEqual(brain._validate_hot_log_sizes(root), [])

                exp_log.write_text(
                    "# Exp\n## Current phase\n"
                    + "\n".join(f"- line {i}" for i in range(90))
                    + "\n---\n",
                    encoding="utf-8",
                )
                errs_lines = brain._validate_hot_log_sizes(root)
                self.assertTrue(any("Current phase exceeds" in e for e in errs_lines))

                disc_log.write_text(
                    "x" * (brain.MAX_HOT_LOG_BYTES + 1), encoding="utf-8"
                )
                errs_bytes = brain._validate_hot_log_sizes(root)
                self.assertTrue(any("hot log exceeds" in e for e in errs_bytes))

    def test_audit_fails_on_broken_link_and_hygiene_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_minimal_repo(root)
            (root / "AGENTS.md").write_text(
                "[broken](missing.md)\n.cursor/rules\n",
                encoding="utf-8",
            )
            with (
                self._patch_repo(root),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                code = brain.audit()
            self.assertEqual(code, 1)
            self.assertIn("broken relative link (missing.md)", out.getvalue())
            self.assertIn("disallowed legacy/path token (.cursor/)", out.getvalue())

    def test_audit_rejects_hardcoded_log_ids_in_rules_and_skills_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_minimal_repo(root)
            (root / ".agents" / "rules" / "git.md").write_text(
                "---\ndescription: Git\ntrigger: model_decision\n---\n"
                "See EXP-YYYYMMDD-NN template and EXP-20261205-05.\n",
                encoding="utf-8",
            )
            (root / ".agents" / "skills" / "demo-skill" / "SKILL.md").write_text(
                "---\nname: demo-skill\ndescription: Demo\n---\n"
                "Baseline NOTE-20261205-01 and JRN-YYYYMMDD-NN.\n",
                encoding="utf-8",
            )
            with (
                self._patch_repo(root),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                code = brain.audit()
            self.assertEqual(code, 1)
            text = out.getvalue()
            self.assertIn("hardcoded log ID (EXP-20261205-05)", text)
            self.assertIn("hardcoded log ID (NOTE-20261205-01)", text)
            self.assertNotIn("EXP-YYYYMMDD-NN", text)
            self.assertNotIn("JRN-YYYYMMDD-NN", text)

    def test_validate_hot_log_sizes_rejects_inline_entry_outside_fences(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            jrn_log = root / "docs" / "agents" / "self-journal.md"
            jrn_log.parent.mkdir(parents=True)
            jrn_log.write_text(
                "# Journal\n\n```markdown\n### JRN-20261204-01: Template\n```\n",
                encoding="utf-8",
            )
            self.assertEqual(brain._validate_hot_log_sizes(root), [])

            jrn_log.write_text(
                "# Journal\n\n### JRN-20261204-01: Inline entry\n",
                encoding="utf-8",
            )
            errs = brain._validate_hot_log_sizes(root)
            self.assertTrue(
                any("inline full entry heading" in e for e in errs),
                errs,
            )

    def test_validate_sharded_log_dirs_flags_flat_mismatched_and_legacy_monolith(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            jrn_dir = root / "docs" / "agents" / "journal"
            (jrn_dir / "2026-12-04").mkdir(parents=True)
            (jrn_dir / "INDEX_ARCHIVE.md").write_text("# Arch\n", encoding="utf-8")
            (jrn_dir / "2026-12-04" / "JRN-20261204-01.md").write_text(
                "# JRN-20261204-01\n", encoding="utf-8"
            )
            self.assertEqual(brain._validate_sharded_log_dirs(root), [])

            exp_dir = root / "docs" / "research" / "experiments"
            exp_dir.mkdir(parents=True)
            (exp_dir / "EXP-20261204-01.md").write_text("# Flat\n", encoding="utf-8")
            (jrn_dir / "2026-12-03").mkdir(parents=True)
            (jrn_dir / "2026-12-03" / "JRN-20261204-02.md").write_text(
                "# Wrong date\n", encoding="utf-8"
            )
            arch_dir = root / "docs" / "agents" / "archive"
            arch_dir.mkdir(parents=True)
            (arch_dir / "self-journal-2026.md").write_text("# Old\n", encoding="utf-8")

            errs = brain._validate_sharded_log_dirs(root)
            self.assertTrue(any("stray flat file" in e for e in errs), errs)
            self.assertTrue(
                any("expected date folder 2026-12-04" in e for e in errs), errs
            )
            self.assertTrue(
                any("unsharded legacy journal monolith" in e for e in errs), errs
            )

    def test_validate_recent_journal_receipts_checks_root_cause_and_artifacts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            real_art = root / "src" / "real.py"
            real_art.parent.mkdir(parents=True)
            real_art.write_text("# ok\n", encoding="utf-8")
            jrn_dir = root / "docs" / "agents" / "journal" / "2026-12-19"
            jrn_dir.mkdir(parents=True)

            good = jrn_dir / "JRN-20261219-01.md"
            good.write_text(
                "| **Root cause** | Unit tests mocked the internal helper, masking a silent no-op cache write. |\n"
                "| **Artifact** | `src/real.py` |\n",
                encoding="utf-8",
            )
            self.assertEqual(brain._validate_recent_journal_receipts(root), [])

            # Legacy dates before cutoff are skipped.
            old_dir = root / "docs" / "agents" / "journal" / "2026-12-18"
            old_dir.mkdir(parents=True)
            (old_dir / "JRN-20261218-01.md").write_text("# Legacy\n", encoding="utf-8")
            self.assertEqual(brain._validate_recent_journal_receipts(root), [])

            # Shallow root cause + broken artifact path fail.
            bad = jrn_dir / "JRN-20261219-02.md"
            bad.write_text(
                "| **Root cause** | Too short excuse. |\n"
                "| **Artifact** | `scripts/does_not_exist.py` |\n",
                encoding="utf-8",
            )
            errs = brain._validate_recent_journal_receipts(root)
            self.assertTrue(any("missing substantive" in e for e in errs), errs)
            self.assertTrue(any("does not exist on disk" in e for e in errs), errs)

            # Long non-causal boilerplate excuse without concrete mechanism fails.
            boilerplate = jrn_dir / "JRN-20261219-03.md"
            boilerplate.write_text(
                "| **Root cause** | We forgot to handle this properly today and just missed this situation completely. |\n"
                "| **Artifact** | `src/real.py` |\n",
                encoding="utf-8",
            )
            errs2 = brain._validate_recent_journal_receipts(root)
            self.assertTrue(
                any("JRN-20261219-03.md" in e and "non-causal" in e for e in errs2),
                errs2,
            )

            # Real path containing "NN" (like src/INNER.py) must NOT be skipped;
            # overly broad single words (code/path/config/rule) alone must fail causal check.
            nn_jrn = jrn_dir / "JRN-20261219-04.md"
            nn_jrn.write_text(
                "| **Root cause** | The code path had a config rule issue that caused drift in output. |\n"
                "| **Artifact** | `src/INNER.py`, `docs/agents/journal/JRN-YYYYMMDD-NN.md` |\n",
                encoding="utf-8",
            )
            errs3 = brain._validate_recent_journal_receipts(root)
            self.assertTrue(
                any("JRN-20261219-04.md" in e and "non-causal" in e for e in errs3),
                errs3,
            )
            self.assertTrue(
                any("JRN-20261219-04.md" in e and "src/INNER.py" in e for e in errs3),
                errs3,
            )
            self.assertFalse(
                any("JRN-YYYYMMDD-NN.md" in e for e in errs3),
                errs3,
            )

    def test_live_repo_passes_audit_agent_brain(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = brain.audit()
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("OK - agent setup clean.", out.getvalue())

    def test_audit_agent_brain_remaining_edge_branches(self) -> None:
        from tools.agent import audit_journal_receipts

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Missing dirs return empty lists.
            with self._patch_repo(root):
                self.assertEqual(brain.load_rules(), [])
                self.assertEqual(brain.load_skills(), [])
                self.assertEqual(
                    brain._validate_rules(
                        [
                            {
                                "file": "x.md",
                                "description": "d",
                                "trigger": "model_decision",
                                "always_apply": "false",
                                "globs": "",
                            }
                        ]
                    ),
                    [],
                )
                self.assertEqual(
                    brain._validate_context_budgets(
                        [{"file": "missing.md", "always_apply": "false"}],
                        [{"dir": "missing_skill"}],
                    ),
                    [],
                )
            # README skipped in rules dir, empty anchor skipped in links, broken link in hot log,
            # nested & bad-kind sharded files, outside-repo path, and main().
            rules = root / ".agents" / "rules"
            rules.mkdir(parents=True)
            (rules / "README.md").write_text("# readme\n", encoding="utf-8")
            self.assertEqual(
                brain._broken_relative_links(
                    root / "a.md", "[x]( #sec ) [y](docs/a.md#)", root
                ),
                ["docs/a.md#"],
            )
            hot = root / "docs" / "research" / "EXPERIMENT_LOG.md"
            hot.parent.mkdir(parents=True)
            hot.write_text("[bad](nope.md)\n", encoding="utf-8")
            self.assertTrue(
                any(
                    "broken relative link" in e
                    for e in brain._validate_hot_log_sizes(root)
                )
            )
            nested = root / "docs" / "research" / "experiments" / "a" / "b" / "c.md"
            nested.parent.mkdir(parents=True)
            nested.write_text("# n\n", encoding="utf-8")
            bad_kind = (
                root / "docs" / "research" / "experiments" / "2026-12-01" / "bad.md"
            )
            bad_kind.parent.mkdir(parents=True)
            bad_kind.write_text("# b\n", encoding="utf-8")
            sh_errs = brain._validate_sharded_log_dirs(root)
            self.assertTrue(any("expected <YYYY-MM-DD>" in e for e in sh_errs))
            self.assertTrue(any("invalid EXP filename" in e for e in sh_errs))

            # Journal receipt broken markdown link & missing artifact.
            jrn_dir = root / "docs" / "agents" / "journal" / "2026-12-20"
            jrn_dir.mkdir(parents=True)
            (jrn_dir / "JRN-20261220-01.md").write_text(
                "| **Root cause** | Missing validator gate allowed broken markdown links to pass silently. |\n"
                "| **Artifact** | [broken](no_such_file.md) |\n",
                encoding="utf-8",
            )
            (jrn_dir / "JRN-20261220-02.md").write_text(
                "| **Root cause** | Missing validator gate allowed empty artifact entries to pass silently. |\n"
                "| **Artifact** | nothing here |\n",
                encoding="utf-8",
            )
            j_errs = audit_journal_receipts.validate_recent_journal_receipts(root)
            self.assertTrue(any("broken `**Artifact**` link" in e for e in j_errs))
            self.assertTrue(any("missing repo-relative" in e for e in j_errs))

            # External file in active markdown fallback + main() (use a clean repo root).
            clean_root = root / "clean_main"
            clean_root.mkdir()
            ext_dir = root.parent / "ext_outside"
            ext_dir.mkdir(exist_ok=True)
            ext_md = ext_dir / "AGENTS.md"
            ext_md.write_text("# ext\n", encoding="utf-8")
            with (
                mock.patch.object(brain, "REPO", clean_root),
                mock.patch.object(brain, "AGENTS_MD", ext_md),
                mock.patch.object(brain, "RULES_DIR", clean_root / ".agents" / "rules"),
                mock.patch.object(
                    brain, "SKILLS_DIR", clean_root / ".agents" / "skills"
                ),
                mock.patch.object(brain, "CLAUDE_MD", clean_root / "CLAUDE.md"),
                mock.patch.object(brain, "PROJECT_LAYOUT", clean_root / "none.md"),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(SystemExit) as ctx,
            ):
                brain.main()
            self.assertEqual(ctx.exception.code, 0)
            # Cover README.md skip in load_rules, anchor-only link skip, and missing AGENTS.md.
            r_dir = clean_root / ".agents" / "rules"
            r_dir.mkdir(parents=True)
            (r_dir / "README.md").write_text("# readme\n", encoding="utf-8")
            with mock.patch.object(brain, "RULES_DIR", r_dir):
                self.assertEqual(brain.load_rules(), [])
            self.assertEqual(
                brain._broken_relative_links(ext_md, "[sec]( #heading )", clean_root),
                [],
            )
            self.assertEqual(
                brain._broken_relative_links(ext_md, "[sec](file.md#h)", clean_root),
                ["file.md#h"],
            )
            with (
                mock.patch.object(brain, "AGENTS_MD", clean_root / "no_agents.md"),
                mock.patch.object(brain, "CLAUDE_MD", clean_root / "no_claude.md"),
                mock.patch.object(brain, "RULES_DIR", clean_root / "no_rules"),
                mock.patch.object(brain, "SKILLS_DIR", clean_root / "no_skills"),
                mock.patch.object(brain, "PROJECT_LAYOUT", clean_root / "no_pl.md"),
            ):
                self.assertEqual(brain._active_markdown_files(), [])
            # Valid markdown link in JRN receipt passes audit_journal_receipts 83->81 branch.
            j_ok = clean_root / "docs" / "agents" / "journal" / "2026-12-20"
            j_ok.mkdir(parents=True, exist_ok=True)
            (clean_root / "valid_target.md").write_text("ok\n", encoding="utf-8")
            (j_ok / "JRN-20261220-01.md").write_text(
                "| **Root cause** | Concrete root cause description explaining the exact missing gate. |\n"
                "| **Artifact** | [valid](../../../../valid_target.md) |\n",
                encoding="utf-8",
            )
            self.assertEqual(
                audit_journal_receipts.validate_recent_journal_receipts(clean_root), []
            )


if __name__ == "__main__":
    unittest.main()
