from __future__ import annotations

import pathlib
import tempfile
import unittest

from tools import sync_doc_indexes


def _seed_mini_repo(root: pathlib.Path) -> None:
    """Create minimal hot + archive markdown scaffolds for all 3 tracks."""
    for spec in sync_doc_indexes.TRACKS:
        hot_path = root / spec.hot_rel
        hot_path.parent.mkdir(parents=True, exist_ok=True)
        hot_path.write_text(
            f"# Header\n\n## Recent\n\n{spec.header_line}\n{spec.separator_line}\n",
            encoding="utf-8",
        )
        arch_path = root / spec.sharded_rel / "INDEX_ARCHIVE.md"
        arch_path.parent.mkdir(parents=True, exist_ok=True)
        arch_path.write_text(
            f"{spec.archive_title}\n\n{spec.archive_intro}\n\n"
            f"{spec.header_line}\n{spec.separator_line}\n",
            encoding="utf-8",
        )


class SyncDocIndexesTest(unittest.TestCase):
    def test_frontmatter_single_source_of_truth_and_legacy_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            _seed_mini_repo(root)

            # Seed one legacy handcrafted NOTE row (no frontmatter) in hot index
            # AND one brand-new NOTE file with frontmatter (single-file write!).
            legacy_note = root / "docs/research/notes/2026-12-01/NOTE-20261201-01.md"
            legacy_note.parent.mkdir(parents=True, exist_ok=True)
            legacy_note.write_text("# NOTE-20261201-01: Old title\n", encoding="utf-8")
            hot_notes = root / "docs/research/DISCUSSION_NOTES.md"
            hot_notes.write_text(
                hot_notes.read_text(encoding="utf-8")
                + "| [NOTE-20261201-01](notes/2026-12-01/NOTE-20261201-01.md) "
                "| 2026-12-01 10:00:00 | **Handcrafted legacy summary** |\n",
                encoding="utf-8",
            )

            new_note = root / "docs/research/notes/2026-12-13/NOTE-20261213-01.md"
            new_note.parent.mkdir(parents=True, exist_ok=True)
            new_note.write_text(
                "---\n"
                "timestamp: 2026-12-13 09:12:00\n"
                'topic: "Generated from frontmatter | pipe-safe"\n'
                "---\n"
                "# NOTE-20261213-01\n",
                encoding="utf-8",
            )

            # Seed an unindexed EXP file without frontmatter (fallback #2) and a
            # frontmatter JRN file.
            orphan_exp = (
                root / "docs/research/experiments/2026-12-04/EXP-20261204-09.md"
            )
            orphan_exp.parent.mkdir(parents=True, exist_ok=True)
            orphan_exp.write_text(
                "# EXP-20261204-09: Orphan experiment\n\n"
                "| Field | Value |\n| --- | --- |\n"
                "| **Stage tag** | `train` |\n"
                "| **Hypothesis** | Does fallback work? |\n",
                encoding="utf-8",
            )

            new_jrn = root / "docs/agents/journal/2026-12-13/JRN-20261213-01.md"
            new_jrn.parent.mkdir(parents=True, exist_ok=True)
            new_jrn.write_text(
                "---\n"
                "timestamp: 2026-12-13 13:14:00\n"
                "category: mistake\n"
                'title: "Single-source-of-truth index"\n'
                "---\n"
                "# JRN-20261213-01\n",
                encoding="utf-8",
            )

            self.assertEqual(
                sync_doc_indexes.main(["--repo-root", str(root), "--check"]), 1
            )
            self.assertEqual(sync_doc_indexes.main(["--repo-root", str(root)]), 0)
            self.assertEqual(
                sync_doc_indexes.main(["--repo-root", str(root), "--check"]), 0
            )

            notes_text = hot_notes.read_text(encoding="utf-8")
            self.assertIn(r"Generated from frontmatter \| pipe-safe", notes_text)
            self.assertIn("**Handcrafted legacy summary**", notes_text)
            self.assertLess(
                notes_text.index("NOTE-20261213-01"),
                notes_text.index("NOTE-20261201-01"),
            )

            exp_text = (root / "docs/research/EXPERIMENT_LOG.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("EXP-20261204-09", exp_text)
            self.assertIn("Does fallback work?", exp_text)

            jrn_text = (root / "docs/agents/self-journal.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("Single-source-of-truth index", jrn_text)

    def test_rolls_rows_beyond_hot_cap_and_rewrites_archive_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            _seed_mini_repo(root)

            # Create 23 JRN entries: 20 should stay hot, 3 oldest roll to archive.
            for idx in range(1, 24):
                jrn_id = f"JRN-20261201-{idx:02d}"
                path = root / f"docs/agents/journal/2026-12-01/{jrn_id}.md"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    "---\n"
                    f"timestamp: 2026-12-01 00:{idx:02d}:00\n"
                    "category: fix\n"
                    f'title: "Entry {idx}"\n'
                    "---\n",
                    encoding="utf-8",
                )

            stale = sync_doc_indexes.sync_repo(root, check=False)
            self.assertTrue(stale)
            self.assertEqual(sync_doc_indexes.sync_repo(root, check=True), [])

            hot_text = (root / "docs/agents/self-journal.md").read_text(
                encoding="utf-8"
            )
            arch_text = (root / "docs/agents/journal/INDEX_ARCHIVE.md").read_text(
                encoding="utf-8"
            )
            # Newest 20 (23 down to 04) in hot with journal/ prefix
            self.assertIn("(journal/2026-12-01/JRN-20261201-23.md)", hot_text)
            self.assertIn("(journal/2026-12-01/JRN-20261201-04.md)", hot_text)
            self.assertNotIn("JRN-20261201-03", hot_text)
            # Oldest 3 (03, 02, 01) in archive with relative 2026-12-01/ prefix
            self.assertIn("(2026-12-01/JRN-20261201-03.md)", arch_text)
            self.assertIn("(2026-12-01/JRN-20261201-01.md)", arch_text)
            self.assertNotIn("JRN-20261201-04", arch_text)
            self.assertNotIn("(journal/2026-12-01/", arch_text)

    def test_parse_frontmatter_handles_quotes_and_missing_block(self) -> None:
        self.assertEqual(sync_doc_indexes.parse_frontmatter("# No frontmatter\n"), {})
        fm = sync_doc_indexes.parse_frontmatter(
            "---\n# comment\nstage_tag: '`train`'\noutcome: \"ID 0.9149\"\n---\nbody\n"
        )
        self.assertEqual(fm, {"stage_tag": "`train`", "outcome": "ID 0.9149"})
