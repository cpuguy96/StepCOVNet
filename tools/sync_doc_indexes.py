"""Deterministic single-source-of-truth index sync for sharded EXP/NOTE/JRN docs.

Option B with legacy fallback:
1. If a sharded ``EXP-*.md`` / ``NOTE-*.md`` / ``JRN-*.md`` file begins with
   YAML frontmatter (``--- ... ---``), its index row is generated purely from
   that frontmatter (single-file write for every new entry).
2. Otherwise, if an existing row for that ID already lives in the hot index or
   sibling ``INDEX_ARCHIVE.md``, that handcrafted legacy row is preserved
   verbatim (rewriting only the relative link path when rolling between hot and
   archive).
3. Otherwise (an unindexed or frontmatter-free new file), metadata is extracted
   from the H1 heading and ``| **Field** | Value |`` / ``**Field:** Value``
   lines so no sharded entry is ever silently orphaned.

Hot indexes keep at most ``hot_cap`` newest rows (also respecting each file's
byte ceiling, e.g. ``< 25 KB`` for ``EXPERIMENT_LOG.md``) and automatically roll
all older rows into ``INDEX_ARCHIVE.md`` with zero duplicates and zero manual
bookkeeping.
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import re
from collections.abc import Sequence

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)
_KV_TABLE_ROW_RE = re.compile(r"^\|\s*\*\*([^*|]+?)\*\*\s*\|\s*(.*?)\s*\|$")
_BOLD_FIELD_RE = re.compile(r"^\*\*([^*:]+?):\*\*\s*(.+?)\s*$")


@dataclasses.dataclass(frozen=True)
class TrackSpec:
    """Configuration for one sharded markdown log track."""

    prefix: str
    hot_rel: str
    sharded_rel: str
    hot_link_prefix: str
    header_line: str
    separator_line: str
    footer_line: str
    archive_title: str
    archive_intro: str
    hot_cap: int = 20
    max_hot_bytes: int = 14_500


TRACKS: tuple[TrackSpec, ...] = (
    TrackSpec(
        prefix="EXP",
        hot_rel="docs/research/EXPERIMENT_LOG.md",
        sharded_rel="docs/research/experiments",
        hot_link_prefix="experiments",
        header_line="| ID | Stage tag | Question | Status | One-line outcome |",
        separator_line="| -- | --------- | -------- | ------ | ---------------- |",
        footer_line="*(Older entries archived in [experiments/INDEX_ARCHIVE.md](experiments/INDEX_ARCHIVE.md).)*",
        archive_title="# Experiment index archive",
        archive_intro=(
            "Historical archive of older `EXP-…` runs stored under "
            "`docs/research/experiments/` (plus earlier index-only runs).\n\n"
            "Back to [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md)."
        ),
        hot_cap=20,
        max_hot_bytes=24_500,
    ),
    TrackSpec(
        prefix="NOTE",
        hot_rel="docs/research/DISCUSSION_NOTES.md",
        sharded_rel="docs/research/notes",
        hot_link_prefix="notes",
        header_line="| ID | Timestamp | Topic |",
        separator_line="| -- | --------- | ----- |",
        footer_line="*(Older notes archived in [notes/INDEX_ARCHIVE.md](notes/INDEX_ARCHIVE.md).)*",
        archive_title="# Discussion notes archive",
        archive_intro=(
            "Historical archive of older `NOTE-…` entries stored under "
            "`docs/research/notes/`.\n\n"
            "Back to [DISCUSSION_NOTES.md](../DISCUSSION_NOTES.md)."
        ),
        hot_cap=20,
        max_hot_bytes=14_500,
    ),
    TrackSpec(
        prefix="JRN",
        hot_rel="docs/agents/self-journal.md",
        sharded_rel="docs/agents/journal",
        hot_link_prefix="journal",
        header_line="| ID | Timestamp | Category | Title |",
        separator_line="| -- | --------- | -------- | ----- |",
        footer_line="*(Older entries archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md).)*",
        archive_title="# Agent self-journal archive",
        archive_intro=(
            "Historical archive of older `JRN-…` receipts stored under "
            "`docs/agents/journal/`.\n\n"
            "Back to [self-journal.md](../self-journal.md)."
        ),
        hot_cap=20,
        max_hot_bytes=14_500,
    ),
)


def _entry_id_regex(prefix: str) -> re.Pattern[str]:
    return re.compile(rf"^({re.escape(prefix)}-(\d{{8}})-(\d{{2,3}})([a-z]?))$")


def _row_id_regex(prefix: str) -> re.Pattern[str]:
    return re.compile(
        rf"^\|\s*\[?({re.escape(prefix)}-\d{{8}}-\d{{2,3}}[a-z]?)\]?(?:\([^)]*\))?\s*\|"
    )


def _sort_key_for_id(entry_id: str, prefix: str) -> tuple[int, int, str]:
    match = _entry_id_regex(prefix).match(entry_id)
    if match is None:
        return (0, 0, entry_id)
    return (int(match.group(2)), int(match.group(3)), match.group(4))


def _sanitize_cell(value: str) -> str:
    cleaned = " ".join(value.replace("\r", " ").replace("\n", " ").split())
    return cleaned.replace("|", r"\|")


def parse_frontmatter(text: str) -> dict[str, str]:
    """Parse flat ``key: value`` YAML frontmatter at the top of ``text``."""
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {}
    result: dict[str, str] = {}
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        result[key.strip().lower()] = val
    return result


def _parse_markdown_fields(text: str, entry_id: str) -> tuple[str, dict[str, str]]:
    """Extract H1 title and ``| **Field** | Value |`` / ``**Field:** Value`` metadata."""
    body = _FRONTMATTER_RE.sub("", text)
    title = ""
    fields: dict[str, str] = {}
    for raw_line in body.splitlines()[:45]:
        line = raw_line.strip()
        if not title and line.startswith("# "):
            heading = line[2:].strip()
            heading = re.sub(
                rf"^{re.escape(entry_id)}\s*[:—–-]\s*", "", heading
            ).strip()
            title = heading
            continue
        m_tbl = _KV_TABLE_ROW_RE.match(line)
        if m_tbl is not None:
            fields.setdefault(m_tbl.group(1).strip().lower(), m_tbl.group(2).strip())
            continue
        m_bold = _BOLD_FIELD_RE.match(line)
        if m_bold is not None:
            fields.setdefault(m_bold.group(1).strip().lower(), m_bold.group(2).strip())
    return title, fields


def _date_dir_from_id(entry_id: str, prefix: str) -> str:
    match = _entry_id_regex(prefix).match(entry_id)
    if match is None:
        return ""
    raw = match.group(2)
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"


def _format_row_cells(
    spec: TrackSpec,
    entry_id: str,
    rel_under_sharded: str,
    cells: Sequence[str],
    *,
    is_hot: bool,
) -> str:
    link = (
        f"{spec.hot_link_prefix}/{rel_under_sharded}" if is_hot else rel_under_sharded
    )
    rendered = [f"[{entry_id}]({link})", *(_sanitize_cell(c) for c in cells)]
    return "| " + " | ".join(rendered) + " |"


def _rewrite_row_for_location(
    row: str,
    spec: TrackSpec,
    entry_id: str,
    rel_under_sharded: str | None,
    *,
    is_hot: bool,
) -> str:
    """Rewrite only the first ID link cell when moving a legacy row hot <-> archive."""
    if rel_under_sharded is None:
        return row
    target = (
        f"{spec.hot_link_prefix}/{rel_under_sharded}" if is_hot else rel_under_sharded
    )
    pattern = re.compile(rf"^\|\s*\[{re.escape(entry_id)}\]\([^)]+\)")
    if pattern.match(row):
        return pattern.sub(f"| [{entry_id}]({target})", row, count=1)
    return row


def _extract_existing_rows(
    text: str, spec: TrackSpec
) -> tuple[dict[str, str], list[tuple[str | None, str]]]:
    """Return ``(id -> row_line, ordered_all_rows)`` from a markdown index table."""
    by_id: dict[str, str] = {}
    ordered: list[tuple[str | None, str]] = []
    row_re = _row_id_regex(spec.prefix)
    in_table = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == spec.header_line:
            in_table = True
            continue
        if in_table:
            if not stripped.startswith("|"):
                in_table = False
                continue
            if re.match(r"^\|\s*-+", stripped):
                continue
            m = row_re.match(stripped)
            entry_id = m.group(1) if m else None
            ordered.append((entry_id, stripped))
            if entry_id is not None and entry_id not in by_id:
                by_id[entry_id] = stripped
    return by_id, ordered


def _row_from_file(
    spec: TrackSpec,
    entry_id: str,
    rel_under_sharded: str,
    text: str,
    *,
    is_hot: bool,
) -> tuple[str | None, str]:
    """Build a row from frontmatter (preferred) or markdown body fallback.

    Returns ``(frontmatter_row_or_None, fallback_row)``.
    """
    fm = parse_frontmatter(text)
    title, fields = _parse_markdown_fields(text, entry_id)
    date_fallback = f"{_date_dir_from_id(entry_id, spec.prefix)} 00:00:00"

    if spec.prefix == "EXP":
        if {"stage_tag", "question", "status", "outcome"} <= fm.keys():
            return (
                _format_row_cells(
                    spec,
                    entry_id,
                    rel_under_sharded,
                    (fm["stage_tag"], fm["question"], fm["status"], fm["outcome"]),
                    is_hot=is_hot,
                ),
                "",
            )
        stage_tag = fm.get("stage_tag") or fields.get("stage tag") or "`eval`"
        question = fm.get("question") or fields.get("hypothesis") or title or entry_id
        status = fm.get("status") or fields.get("status") or "Logged"
        outcome = fm.get("outcome") or title or entry_id
        return (
            None,
            _format_row_cells(
                spec,
                entry_id,
                rel_under_sharded,
                (stage_tag, question, status, outcome),
                is_hot=is_hot,
            ),
        )

    if spec.prefix == "NOTE":
        if {"timestamp", "topic"} <= fm.keys():
            return (
                _format_row_cells(
                    spec,
                    entry_id,
                    rel_under_sharded,
                    (fm["timestamp"], fm["topic"]),
                    is_hot=is_hot,
                ),
                "",
            )
        ts = fm.get("timestamp") or fields.get("timestamp") or date_fallback
        topic = fm.get("topic") or title or entry_id
        return (
            None,
            _format_row_cells(
                spec, entry_id, rel_under_sharded, (ts, topic), is_hot=is_hot
            ),
        )

    # JRN
    if {"timestamp", "category", "title"} <= fm.keys():
        return (
            _format_row_cells(
                spec,
                entry_id,
                rel_under_sharded,
                (fm["timestamp"], fm["category"], fm["title"]),
                is_hot=is_hot,
            ),
            "",
        )
    ts = fm.get("timestamp") or fields.get("timestamp") or date_fallback
    cat = fm.get("category") or fields.get("category") or "fix"
    j_title = fm.get("title") or title or entry_id
    return (
        None,
        _format_row_cells(
            spec, entry_id, rel_under_sharded, (ts, cat, j_title), is_hot=is_hot
        ),
    )


def _split_hot_around_table(hot_text: str, spec: TrackSpec) -> tuple[str, str]:
    """Return ``(prefix_before_header, suffix_after_table_and_footer)``."""
    lines = hot_text.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip() == spec.header_line:
            start_idx = idx
            break
    if start_idx is None:
        raise ValueError(f"{spec.hot_rel}: missing table header {spec.header_line!r}")

    end_idx = start_idx + 1
    while end_idx < len(lines) and lines[end_idx].strip().startswith("|"):
        end_idx += 1
    if end_idx < len(lines) and "INDEX_ARCHIVE.md" in lines[end_idx]:
        end_idx += 1

    prefix = "\n".join(lines[:start_idx])
    suffix = "\n".join(lines[end_idx:])
    return prefix, suffix


def _render_hot_doc(
    prefix_text: str,
    suffix_text: str,
    spec: TrackSpec,
    hot_rows: Sequence[str],
    *,
    has_archive_rows: bool,
) -> str:
    parts = [prefix_text, spec.header_line, spec.separator_line, *hot_rows]
    if has_archive_rows:
        parts.append(spec.footer_line)
    if suffix_text:
        parts.append(suffix_text)
    return "\n".join(parts) + "\n"


def _render_archive_doc(spec: TrackSpec, archive_rows: Sequence[str]) -> str:
    parts = [
        spec.archive_title,
        "",
        spec.archive_intro,
        "",
        spec.header_line,
        spec.separator_line,
        *archive_rows,
    ]
    return "\n".join(parts) + "\n"


def build_synced_docs(
    repo_root: pathlib.Path, spec: TrackSpec
) -> tuple[str, str, int, int]:
    """Compute canonical ``(hot_text, archive_text, n_hot, n_archive)`` for ``spec``."""
    hot_path = repo_root / spec.hot_rel
    sharded_dir = repo_root / spec.sharded_rel
    archive_path = sharded_dir / "INDEX_ARCHIVE.md"

    hot_text = hot_path.read_text(encoding="utf-8")
    archive_text = (
        archive_path.read_text(encoding="utf-8") if archive_path.is_file() else ""
    )

    hot_by_id, _ = _extract_existing_rows(hot_text, spec)
    arch_by_id, arch_ordered = _extract_existing_rows(archive_text, spec)
    existing_by_id = {**arch_by_id, **hot_by_id}

    id_re = _entry_id_regex(spec.prefix)
    file_map: dict[str, tuple[str, pathlib.Path]] = {}
    for md_path in sorted(sharded_dir.rglob(f"{spec.prefix}-*.md")):
        if id_re.match(md_path.stem):
            rel = md_path.relative_to(sharded_dir).as_posix()
            file_map[md_path.stem] = (rel, md_path)

    # Canonical rows for all dated IDs (sharded files + index-only IDs).
    all_ids = sorted(
        set(file_map.keys()) | set(existing_by_id.keys()),
        key=lambda eid: _sort_key_for_id(eid, spec.prefix),
        reverse=True,
    )

    # Preserve any un-ID'd legacy archive rows (e.g. non-standard historical rows).
    extra_legacy_rows = [row for eid, row in arch_ordered if eid is None]

    def _row_for(entry_id: str, *, is_hot: bool) -> str:
        if entry_id in file_map:
            rel, path = file_map[entry_id]
            fm_row, fallback_row = _row_from_file(
                spec,
                entry_id,
                rel,
                path.read_text(encoding="utf-8"),
                is_hot=is_hot,
            )
            if fm_row is not None:
                return fm_row
            if entry_id in existing_by_id:
                return _rewrite_row_for_location(
                    existing_by_id[entry_id], spec, entry_id, rel, is_hot=is_hot
                )
            return fallback_row
        return existing_by_id[entry_id]

    prefix_text, suffix_text = _split_hot_around_table(hot_text, spec)

    # Select up to hot_cap newest rows that also stay within max_hot_bytes.
    hot_ids: list[str] = []
    for entry_id in all_ids[: spec.hot_cap]:
        candidate_ids = [*hot_ids, entry_id]
        candidate_rows = [_row_for(eid, is_hot=True) for eid in candidate_ids]
        rendered = _render_hot_doc(
            prefix_text,
            suffix_text,
            spec,
            candidate_rows,
            has_archive_rows=(
                len(all_ids) > len(candidate_ids) or bool(extra_legacy_rows)
            ),
        )
        if hot_ids and len(rendered.encode("utf-8")) > spec.max_hot_bytes:
            break
        hot_ids = candidate_ids

    hot_id_set = set(hot_ids)
    archive_ids = [eid for eid in all_ids if eid not in hot_id_set]

    hot_rows = [_row_for(eid, is_hot=True) for eid in hot_ids]
    archive_rows = [
        *(_row_for(eid, is_hot=False) for eid in archive_ids),
        *extra_legacy_rows,
    ]
    new_hot = _render_hot_doc(
        prefix_text, suffix_text, spec, hot_rows, has_archive_rows=bool(archive_rows)
    )
    new_archive = _render_archive_doc(spec, archive_rows)
    return new_hot, new_archive, len(hot_rows), len(archive_rows)


def sync_repo(
    repo_root: pathlib.Path = _REPO_ROOT, *, check: bool = False
) -> list[str]:
    """Sync (or verify) all 3 sharded index tracks; return list of stale paths."""
    stale: list[str] = []
    for spec in TRACKS:
        new_hot, new_archive, _, _ = build_synced_docs(repo_root, spec)
        hot_path = repo_root / spec.hot_rel
        archive_path = repo_root / spec.sharded_rel / "INDEX_ARCHIVE.md"
        for path, expected in ((hot_path, new_hot), (archive_path, new_archive)):
            current = path.read_text(encoding="utf-8") if path.is_file() else ""
            if current.replace("\r\n", "\n") != expected:
                stale.append(path.relative_to(repo_root).as_posix())
                if not check:
                    path.write_text(expected, encoding="utf-8")
    return stale


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/sync_doc_indexes.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Synchronize EXP/NOTE/JRN hot indexes (<=20 rows) and sibling "
            "INDEX_ARCHIVE.md files from sharded markdown files (with legacy fallback)."
        )
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify indexes are in sync without modifying files (exit 1 if stale).",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=_REPO_ROOT,
        help="Repository root path (default: auto-detected).",
    )
    args = parser.parse_args(argv)
    stale = sync_repo(args.repo_root, check=args.check)
    if args.check:
        if stale:
            print(
                "Doc indexes out of sync (run `python scripts/sync_doc_indexes.py`): "
                + ", ".join(stale)
            )
            return 1
        print("OK - EXP/NOTE/JRN hot indexes and archives are in sync.")
        return 0
    if stale:
        print("Updated doc indexes: " + ", ".join(stale))
    else:
        print("OK - doc indexes already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
