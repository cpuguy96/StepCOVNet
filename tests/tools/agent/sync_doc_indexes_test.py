from __future__ import annotations

import pathlib
import tempfile
import unittest

from tools.agent import sync_doc_indexes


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

    def test_sync_doc_indexes_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            _seed_mini_repo(root)
            self.assertEqual(
                sync_doc_indexes._sort_key_for_id("LEGACY", "EXP"), (0, 0, "LEGACY")
            )
            self.assertEqual(sync_doc_indexes._date_dir_from_id("LEGACY", "EXP"), "")

            spec = sync_doc_indexes.TRACKS[0]
            # Rewrite row without link keeps original.
            self.assertEqual(
                sync_doc_indexes._rewrite_row_for_location(
                    "| EXP-20261201-01 | x |",
                    spec,
                    "EXP-20261201-01",
                    "a.md",
                    is_hot=True,
                ),
                "| EXP-20261201-01 | x |",
            )
            self.assertEqual(
                sync_doc_indexes._rewrite_row_for_location(
                    "| r |", spec, "EXP-20261201-01", None, is_hot=True
                ),
                "| r |",
            )
            # Missing header raises ValueError.
            with self.assertRaises(ValueError):
                sync_doc_indexes._split_hot_around_table("# no table\n", spec)

            # Bold-field fallback + frontmatter EXP/NOTE/JRN + duplicate/non-ID rows + suffix + byte cap.
            exp_hot = root / spec.hot_rel
            exp_hot.write_text(
                f"# H\n\n{spec.header_line}\n{spec.separator_line}\n"
                "| [EXP-20261201-01](experiments/2026-12-01/EXP-20261201-01.md) | a | b | c | d |\n"
                "| [EXP-20261201-01](experiments/2026-12-01/EXP-20261201-01.md) | dup | b | c | d |\n"
                "| [EXP-20261130-01](experiments/2026-11-30/EXP-20261130-01.md) | idxonly | b | c | d |\n"
                "| [LEGACY](old.md) | leg | b | c | d |\n"
                "*(Older entries archived in [experiments/INDEX_ARCHIVE.md](experiments/INDEX_ARCHIVE.md).)*\n"
                "\n## Trailing\n",
                encoding="utf-8",
            )
            e_fm = root / "docs/research/experiments/2026-12-05/EXP-20261205-01.md"
            e_fm.parent.mkdir(parents=True, exist_ok=True)
            e_fm.write_text(
                "---\nstage_tag: eval\nquestion: q\nstatus: ok\noutcome: o\n---\n# EXP-20261205-01: T\n",
                encoding="utf-8",
            )
            e_stray = root / "docs/research/experiments/README.md"
            e_stray.write_text("ignore\n", encoding="utf-8")
            e_nonmatch = root / "docs/research/experiments/EXP-notes.md"
            e_nonmatch.write_text("ignore\n", encoding="utf-8")
            n_bold = root / "docs/research/notes/2026-12-02/NOTE-20261202-01.md"
            n_bold.parent.mkdir(parents=True, exist_ok=True)
            n_bold.write_text(
                "# NOTE-20261202-01: Bold\n**Timestamp:** 2026-12-02 01:02:03\n",
                encoding="utf-8",
            )
            j_plain = root / "docs/agents/journal/2026-12-02/JRN-20261202-01.md"
            j_plain.parent.mkdir(parents=True, exist_ok=True)
            j_plain.write_text(
                "# JRN-20261202-01: Plain\n**Category:** fix\n", encoding="utf-8"
            )
            e_old = root / "docs/research/experiments/2026-12-01/EXP-20261201-01.md"
            e_old.parent.mkdir(parents=True, exist_ok=True)
            e_old.write_text("# EXP-20261201-01: Legacy\n", encoding="utf-8")

            # Add oversized outcome entry to trigger max_hot_bytes break.
            e_big = root / "docs/research/experiments/2026-12-04/EXP-20261204-01.md"
            e_big.parent.mkdir(parents=True, exist_ok=True)
            e_big.write_text(
                f"---\nstage_tag: eval\nquestion: q\nstatus: ok\noutcome: {'x' * 25000}\n---\n",
                encoding="utf-8",
            )

            self.assertEqual(sync_doc_indexes.main(["--repo-root", str(root)]), 0)
            self.assertEqual(sync_doc_indexes.main(["--repo-root", str(root)]), 0)
            self.assertIn("## Trailing", exp_hot.read_text(encoding="utf-8"))
            self.assertIn(
                "EXP-20261204-01",
                (root / "docs/research/experiments/INDEX_ARCHIVE.md").read_text(
                    encoding="utf-8"
                ),
            )
