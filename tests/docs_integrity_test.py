from __future__ import annotations

import ast
import functools
import os
import pathlib
import posixpath
import re
import shlex
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        ".worktrees",
        "__pycache__",
        "_tmp",
        "build",
        "callbacks",
        "data",
        "dist",
        "experiments",
        "htmlcov",
        "logs",
        "models",
        "models_wsl",
        "node_modules",
        "venv",
    }
)
_SKIP_DOC_PREFIXES = (
    "docs/research/experiments/",
    "docs/research/notes/",
    "docs/research/archive/",
    "docs/agents/journal/",
)
_SKIP_DOC_EXACT: frozenset[str] = frozenset()

_TEMPLATE_LINKS = frozenset(
    {
        "experiments/YYYY-MM-DD/EXP-YYYYMMDD-NN.md",
        "notes/YYYY-MM-DD/NOTE-YYYYMMDD-NN.md",
        "journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md",
    }
)
_TEMPLATE_PATHS = frozenset(
    {
        "docs/research/experiments/YYYY-MM-DD/EXP-YYYYMMDD-NN.md",
        "docs/research/notes/YYYY-MM-DD/NOTE-YYYYMMDD-NN.md",
        "docs/agents/journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md",
        "src/stepcovnet/desktop/ui_dist/",
        "tests/foo_test.py",
        "scripts/bar.py",
        "tools/bar.py",
        "tests/scripts/bar_test.py",
        "tests/tools/bar_test.py",
    }
)

_RETIRED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("train_onset_event", re.compile(r"train_onset_event")),
    ("train_onset_ar", re.compile(r"train_onset_ar")),
    ("onset_events/datasets", re.compile(r"onset_events/datasets")),
    ("onset_events/trainers", re.compile(r"onset_events/trainers")),
    ("eval_ar_onset_offline", re.compile(r"eval_ar_onset_offline")),
    ("eval_onset_event_f1", re.compile(r"eval_onset_event_f1")),
    ("debug_onset_overfit", re.compile(r"debug_onset_overfit")),
    ("configs/ar/", re.compile(r"configs/ar/")),
)
_KERAS_PATTERN = re.compile(r"\.keras\b")

_FENCED_BLOCK_RE = re.compile(r"```([^\n]*)\n(.*?)```", re.DOTALL)
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*$", re.MULTILINE)
_BACKTICK_REPO_PATH_RE = re.compile(
    r"`((?:src|scripts|tools|configs|tests|docs)/[^`\s*{}<>]+)`"
)
_SCRIPT_CMD_RE = re.compile(
    r"(?:python3?|venv[/\\]Scripts[/\\]python\.exe)\s+(scripts/[A-Za-z0-9_]+\.py)(.*)"
)


@functools.cache
def _repo_files_rel_posix() -> frozenset[str]:
    """Return cached repo-relative POSIX paths for tracked and untracked files."""
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=REPO_ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return frozenset(
                line.strip().replace("\\", "/")
                for line in proc.stdout.splitlines()
                if line.strip()
            )
    except OSError:
        pass
    return frozenset()


@functools.cache
def _living_markdown_files() -> tuple[pathlib.Path, ...]:
    """Return sorted living Markdown paths subject to CI doc-integrity checks.

    Returns:
        Sorted tuple of active Markdown files excluding archives and logs.
    """
    try:
        proc = subprocess.run(
            [
                "git",
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                "*.md",
            ],
            cwd=REPO_ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            git_files: list[pathlib.Path] = []
            for rel in sorted(proc.stdout.splitlines()):
                rel = rel.strip().replace("\\", "/")
                if not rel or rel in _SKIP_DOC_EXACT:
                    continue
                if rel.startswith(_SKIP_DOC_PREFIXES):
                    continue
                parts = pathlib.PurePosixPath(rel).parts
                if any(part in _SKIP_DIRS for part in parts[:-1]):
                    continue
                full_p = REPO_ROOT / rel
                if full_p.is_file():
                    git_files.append(full_p)
            return tuple(git_files)
    except OSError:
        pass

    files: list[pathlib.Path] = []
    for root, dirs, filenames in os.walk(REPO_ROOT):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        rel_root = pathlib.Path(root).relative_to(REPO_ROOT).as_posix()
        for filename in sorted(filenames):
            if not filename.endswith(".md"):
                continue
            rel = filename if rel_root == "." else f"{rel_root}/{filename}"
            if rel in _SKIP_DOC_EXACT or rel.startswith(_SKIP_DOC_PREFIXES):
                continue
            files.append(REPO_ROOT / rel)
    return tuple(files)


@functools.cache
def _read_md_text(md_path: pathlib.Path) -> str:
    """Read and cache UTF-8 Markdown contents for integrity checks."""
    return md_path.read_text(encoding="utf-8", errors="replace")


def _github_slug(heading: str) -> str:
    """Compute the GitHub-style anchor slug for a Markdown heading.

    Args:
        heading: Heading text without leading ``#`` markers.

    Returns:
        Lowercase hyphen-separated anchor identifier.
    """
    cleaned = heading.strip().lower()
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
    return re.sub(r"\s", "-", cleaned)


@functools.cache
def _heading_anchors(md_path: pathlib.Path) -> frozenset[str]:
    """Return all valid GitHub-style heading anchors in ``md_path``.

    Args:
        md_path: Path to a Markdown file.

    Returns:
        Frozen set of normalized anchor IDs present outside fenced code blocks.
    """
    text = _read_md_text(md_path)
    text = _FENCED_BLOCK_RE.sub("", text)
    counts: dict[str, int] = {}
    anchors: set[str] = set()
    for match in _HEADING_RE.finditer(text):
        slug = _github_slug(match.group(1))
        if slug in counts:
            counts[slug] += 1
            anchors.add(f"{slug}-{counts[slug]}")
        else:
            counts[slug] = 0
            anchors.add(slug)
    return frozenset(anchors)


@functools.cache
def _extract_script_cli_flags_cached(resolved: pathlib.Path) -> frozenset[str]:
    """Cached wrapper around :func:`_extract_script_cli_flags`."""
    return frozenset(_extract_script_cli_flags(resolved, set()))


def _extract_script_cli_flags(
    py_path: pathlib.Path, seen: set[pathlib.Path] | None = None
) -> set[str]:
    """Extract CLI option flags from ``py_path`` and any thin wrapper targets.

    Args:
        py_path: Path to a CLI Python file under ``scripts/`` or ``src/``.
        seen: Previously visited resolved paths to prevent cycles.

    Returns:
        Set of supported short and long CLI option strings.
    """
    resolved = py_path.resolve()
    if seen is None:
        return set(_extract_script_cli_flags_cached(resolved))
    if resolved in seen or not resolved.is_file():
        return set()
    seen.add(resolved)

    tree = ast.parse(resolved.read_text(encoding="utf-8", errors="replace"))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            opt_args = [
                arg.value
                for arg in node.args
                if isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value.startswith("-")
            ]
            flags.update(opt_args)
            has_bool_opt = any(
                kw.arg == "action" and "BooleanOptionalAction" in ast.unparse(kw.value)
                for kw in node.keywords
            )
            if has_bool_opt:
                flags.update(
                    f"--no-{flag[2:]}" for flag in opt_args if flag.startswith("--")
                )

    if not flags:
        src_root = REPO_ROOT / "src"
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("stepcovnet")
            ):
                pkg_dir = src_root / pathlib.Path(*node.module.split("."))
                for alias in node.names:
                    cand = pkg_dir / f"{alias.name}.py"
                    if cand.is_file():
                        flags |= _extract_script_cli_flags(cand, seen)
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module == "tools" or node.module.startswith("tools."))
            ):
                pkg_dir = REPO_ROOT / pathlib.Path(*node.module.split("."))
                for alias in node.names:
                    cand = pkg_dir / f"{alias.name}.py"
                    if cand.is_file():
                        flags |= _extract_script_cli_flags(cand, seen)
    return flags


def _truncate_quoted_suffix(before_cmd: str, raw_rest: str) -> str:
    """Stop ``raw_rest`` at the closing quote if the script ran inside quotes.

    Args:
        before_cmd: Command line prefix preceding ``scripts/<name>.py``.
        raw_rest: Remaining text after ``scripts/<name>.py``.

    Returns:
        Portion of ``raw_rest`` belonging to the quoted inner command.
    """
    for quote_char in ('"', "'"):
        unescaped_count = len(re.findall(rf"(?<!\\){quote_char}", before_cmd))
        if unescaped_count % 2 == 1:
            end_match = re.search(rf"(?<!\\){quote_char}", raw_rest)
            if end_match is not None:
                return raw_rest[: end_match.start()]
    return raw_rest


def _iter_script_invocations(md_text: str) -> list[tuple[str, list[str]]]:
    """Return ``(script_relpath, long_flags)`` pairs found in shell code fences.

    Args:
        md_text: Raw Markdown document text.

    Returns:
        List of ``(script_relpath, long_flags)`` tuples for each shell
        invocation found in fenced code blocks.
    """
    invocations: list[tuple[str, list[str]]] = []
    for info, block in _FENCED_BLOCK_RE.findall(md_text):
        lang = info.strip().lower().split()[0] if info.strip() else ""
        if lang not in {"", "bash", "sh", "shell", "powershell", "pwsh"}:
            continue
        joined = re.sub(r"[\\`]\s*\r?\n\s*", " ", block)
        for line in joined.splitlines():
            match = _SCRIPT_CMD_RE.search(line)
            if match is None:
                continue
            script_rel = match.group(1)
            raw_rest = _truncate_quoted_suffix(line[: match.start()], match.group(2))
            rest = re.split(r"\s+#", raw_rest, maxsplit=1)[0]
            try:
                tokens = shlex.split(rest)
            except ValueError:
                tokens = rest.split()
            used_flags = [
                tok.split("=", 1)[0] for tok in tokens if tok.startswith("--")
            ]
            invocations.append((script_rel, used_flags))
    return invocations


def test_living_markdown_relative_links_and_anchors() -> None:
    """Verify every relative link and heading anchor in living docs resolves."""
    failures: list[str] = []
    known_files = _repo_files_rel_posix()
    exists_cache: dict[str, bool] = {}
    is_file_cache: dict[str, bool] = {}
    for md_path in _living_markdown_files():
        rel_src = md_path.relative_to(REPO_ROOT).as_posix()
        rel_src_dir = posixpath.dirname(rel_src)
        text = _FENCED_BLOCK_RE.sub("", _read_md_text(md_path))
        for match in _MARKDOWN_LINK_RE.finditer(text):
            target = match.group(2).strip()
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            if target in _TEMPLATE_LINKS:
                continue
            if "#" in target:
                path_part, anchor = target.split("#", 1)
            else:
                path_part, anchor = target, ""

            target_rel = (
                posixpath.normpath(posixpath.join(rel_src_dir, path_part))
                if path_part
                else rel_src
            )
            in_index = not target_rel.startswith("..") and target_rel in known_files
            norm_fs = os.path.normpath(
                str(md_path.parent / path_part) if path_part else str(md_path)
            )

            if in_index:
                dest_exists = True
                dest_is_file = True
            else:
                dest_exists = exists_cache.get(norm_fs)
                if dest_exists is None:
                    dest_exists = pathlib.Path(norm_fs).exists()
                    exists_cache[norm_fs] = dest_exists
                dest_is_file = False

            if not dest_exists:
                failures.append(f"{rel_src}: broken link -> {target}")
            elif anchor and norm_fs.endswith(".md"):
                if not dest_is_file:
                    cached_file = is_file_cache.get(norm_fs)
                    if cached_file is None:
                        cached_file = pathlib.Path(norm_fs).is_file()
                        is_file_cache[norm_fs] = cached_file
                    dest_is_file = cached_file
                if dest_is_file and anchor.lower() not in _heading_anchors(
                    pathlib.Path(norm_fs)
                ):
                    failures.append(f"{rel_src}: missing heading anchor -> {target}")

    assert not failures, "Broken links or heading anchors:\n" + "\n".join(failures)


def test_living_markdown_backticked_repo_paths_exist() -> None:
    """Verify every backticked repo path reference in living docs exists on clean checkout."""
    missing: list[str] = []
    known_files = _repo_files_rel_posix()
    known_dirs: set[str] = set()
    for rel_file in known_files:
        cur = posixpath.dirname(rel_file)
        while cur:
            known_dirs.add(cur)
            known_dirs.add(f"{cur}/")
            cur = posixpath.dirname(cur)
    for md_path in _living_markdown_files():
        rel_src = md_path.relative_to(REPO_ROOT).as_posix()
        seen: set[str] = set()
        text = _read_md_text(md_path)
        for match in _BACKTICK_REPO_PATH_RE.finditer(text):
            candidate = match.group(1).rstrip(".,;:)")
            if candidate in seen or candidate in _TEMPLATE_PATHS or "..." in candidate:
                continue
            seen.add(candidate)
            if candidate in known_files or candidate in known_dirs:
                continue
            missing.append(f"{rel_src}: `{candidate}`")

    assert not missing, "Missing repo paths referenced in living docs:\n" + "\n".join(
        missing
    )


def test_living_markdown_cli_flags_match_argparse() -> None:
    """Verify CLI flags documented in fenced code blocks exist on each tracked script."""
    errors: list[str] = []
    known_files = _repo_files_rel_posix()
    for md_path in _living_markdown_files():
        rel_src = md_path.relative_to(REPO_ROOT).as_posix()
        text = _read_md_text(md_path)
        for script_rel, used_flags in _iter_script_invocations(text):
            script_path = REPO_ROOT / script_rel
            if not script_path.is_file():
                errors.append(f"{rel_src}: missing script {script_rel}")
                continue
            if known_files and script_rel not in known_files:
                errors.append(f"{rel_src}: gitignored script {script_rel}")
                continue
            known = _extract_script_cli_flags_cached(script_path.resolve())
            unknown = [flag for flag in used_flags if flag not in known]
            if unknown:
                errors.append(f"{rel_src}: {script_rel} unknown CLI flag(s) {unknown}")

    assert not errors, "Invalid CLI flags in living docs:\n" + "\n".join(errors)


def test_living_markdown_has_no_retired_references() -> None:
    """Reject retired Keras/AR identifiers in non-archived living documentation."""
    hits: list[str] = []
    for md_path in _living_markdown_files():
        rel_src = md_path.relative_to(REPO_ROOT).as_posix()
        for line_no, line in enumerate(_read_md_text(md_path).splitlines(), start=1):
            for label, pattern in _RETIRED_PATTERNS:
                if pattern.search(line):
                    hits.append(f"{rel_src}:{line_no} [{label}]: {line.strip()}")
            if rel_src != "docs/research/PAPER_LEDGER.md" and _KERAS_PATTERN.search(
                line
            ):
                hits.append(f"{rel_src}:{line_no} [.keras]: {line.strip()}")

    assert not hits, "Retired doc references found in living docs:\n" + "\n".join(hits)


def test_cli_flag_helpers_handle_wrappers_and_quoted_commands() -> None:
    """Unit-test wrapper resolution, BooleanOptionalAction, quotes, and slugs."""
    mert_flags = _extract_script_cli_flags(
        REPO_ROOT / "scripts" / "extract_mert_features.py"
    )
    assert "--training_index_path" in mert_flags
    assert "--data_root" not in mert_flags

    eval_sel_flags = _extract_script_cli_flags(
        REPO_ROOT / "scripts" / "eval_selection.py"
    )
    assert "--checkpoint" in eval_sel_flags
    assert "--diagnose_freerun" in eval_sel_flags

    gen_flags = _extract_script_cli_flags(REPO_ROOT / "scripts" / "generate.py")
    assert "--snap_beats" in gen_flags
    assert "--no-snap_beats" in gen_flags

    sample_md = (
        "```bash\n"
        'bash scripts/colab_run_remote.sh --command "python scripts/eval_selection.py '
        '--checkpoint x.pt --diagnose_grounding" --max-poll-seconds 60 --keep\n'
        "```\n"
    )
    parsed = list(_iter_script_invocations(sample_md))
    assert parsed == [
        ("scripts/eval_selection.py", ["--checkpoint", "--diagnose_grounding"])
    ]
    assert _github_slug("Anti-spam (all profiles)") == "anti-spam-all-profiles"


def test_sharded_docs_grouped_by_date_and_archive_links_valid() -> None:
    """Verify sharded EXP/NOTE/JRN docs live in YYYY-MM-DD folders and archives resolve."""
    entry_re = re.compile(r"^(EXP|NOTE|JRN)-(\d{4})(\d{2})(\d{2})-([A-Za-z0-9]+)\.md$")
    sharded_roots = (
        (REPO_ROOT / "docs" / "research" / "experiments", "EXP"),
        (REPO_ROOT / "docs" / "research" / "notes", "NOTE"),
        (REPO_ROOT / "docs" / "agents" / "journal", "JRN"),
    )
    known_files = _repo_files_rel_posix()
    errors: list[str] = []

    for sharded_dir, kind in sharded_roots:
        assert sharded_dir.is_dir(), f"Missing sharded directory: {sharded_dir}"
        sharded_rel_posix = sharded_dir.relative_to(REPO_ROOT).as_posix()

        root_mds: list[str] = []
        nested_rels: list[tuple[str, ...]] = []
        known_sharded: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(sharded_dir):
            dirnames.sort()
            rel_dir = os.path.relpath(dirpath, sharded_dir).replace("\\", "/")
            for fname in sorted(filenames):
                if rel_dir == ".":
                    known_sharded.add(fname)
                    if fname.endswith(".md"):
                        root_mds.append(fname)
                else:
                    rel_posix = f"{rel_dir}/{fname}"
                    known_sharded.add(rel_posix)
                    if fname.endswith(".md"):
                        nested_rels.append(tuple(rel_posix.split("/")))

        for root_name in root_mds:
            if root_name != "INDEX_ARCHIVE.md":
                errors.append(
                    f"{sharded_rel_posix}/{root_name}: unexpected root markdown file"
                )

        for parts in nested_rels:
            rel_posix = "/".join(parts)
            if len(parts) != 2:
                errors.append(
                    f"{sharded_rel_posix}/{rel_posix}: expected <YYYY-MM-DD>/<file>.md"
                )
                continue
            date_dir, filename = parts
            match = entry_re.match(filename)
            if match is None or match.group(1) != kind:
                errors.append(
                    f"{sharded_rel_posix}/{rel_posix}: invalid {kind} filename"
                )
                continue
            expected_dir = f"{match.group(2)}-{match.group(3)}-{match.group(4)}"
            if date_dir != expected_dir:
                errors.append(
                    f"{sharded_rel_posix}/{rel_posix}: expected folder {expected_dir}"
                )

        archive_path = sharded_dir / "INDEX_ARCHIVE.md"
        assert archive_path.is_file(), f"Missing archive index: {archive_path}"
        archive_text = _FENCED_BLOCK_RE.sub("", _read_md_text(archive_path))
        ext_file_cache: dict[str, bool] = {}
        for link_match in _MARKDOWN_LINK_RE.finditer(archive_text):
            target = link_match.group(2).strip()
            if target.startswith(("http://", "https://", "mailto:", "file://", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not re.search(
                r"(?:(?:EXP|NOTE|JRN)-[^/]+\.md|EXPERIMENT_LOG\.md|DISCUSSION_NOTES\.md|self-journal\.md)$",
                path_part,
            ):
                continue
            norm_target = posixpath.normpath(path_part)
            if not norm_target.startswith(".."):
                ok = (
                    norm_target in known_sharded
                    or (archive_path.parent / norm_target).is_file()
                )
            else:
                repo_rel = posixpath.normpath(
                    posixpath.join(sharded_rel_posix, path_part)
                )
                if not repo_rel.startswith("..") and repo_rel in known_files:
                    ok = True
                else:
                    ok = ext_file_cache.get(norm_target)
                    if ok is None:
                        ok = pathlib.Path(
                            os.path.normpath(str(archive_path.parent / path_part))
                        ).is_file()
                        ext_file_cache[norm_target] = ok
            if not ok:
                errors.append(
                    f"{sharded_rel_posix}/INDEX_ARCHIVE.md: broken link -> {target}"
                )

    assert not errors, "Sharded doc layout errors:\n" + "\n".join(errors)


def test_hot_index_row_caps_and_no_archive_duplicates() -> None:
    """Enforce <=20 hot-index rows and zero hot/archive duplicates across sharded logs."""
    specs = (
        ("docs/research/EXPERIMENT_LOG.md", "docs/research/experiments", "EXP"),
        ("docs/research/DISCUSSION_NOTES.md", "docs/research/notes", "NOTE"),
        ("docs/agents/self-journal.md", "docs/agents/journal", "JRN"),
    )
    errors: list[str] = []
    heading_count_re = re.compile(r"^##\s+Recent\s+\w+\s*\((\d+)\)\s*$", re.MULTILINE)
    for hot_rel, sharded_rel, prefix in specs:
        hot_text = _read_md_text(REPO_ROOT / hot_rel)
        arch_text = _read_md_text(REPO_ROOT / sharded_rel / "INDEX_ARCHIVE.md")
        row_re = re.compile(rf"^\|\s*\[({prefix}-\d{{8}}-\d{{2}})\]", re.MULTILINE)
        hot_ids = row_re.findall(hot_text)
        arch_ids = set(row_re.findall(arch_text))
        if len(hot_ids) > 20:
            errors.append(
                f"{hot_rel}: {len(hot_ids)} hot index rows exceeds cap of 20 "
                f"(roll older rows into {sharded_rel}/INDEX_ARCHIVE.md)"
            )
        dupes = sorted(set(hot_ids) & arch_ids)
        if dupes:
            errors.append(
                f"{hot_rel}: {len(dupes)} row(s) duplicated in "
                f"{sharded_rel}/INDEX_ARCHIVE.md: {dupes[:5]}"
            )
        for m in heading_count_re.finditer(hot_text):
            count = int(m.group(1))
            if count > 20:
                errors.append(
                    f"{hot_rel}: heading count ({count}) exceeds hot cap of 20"
                )
    from tools.agent import sync_doc_indexes

    stale = sync_doc_indexes.sync_repo(REPO_ROOT, check=True)
    if stale:
        errors.append(
            "Doc indexes out of sync (run `python scripts/sync_doc_indexes.py`): "
            + ", ".join(stale)
        )
    assert not errors, "Hot-index hygiene errors:\n" + "\n".join(errors)


def test_new_journal_entries_include_root_cause() -> None:
    """Enforce substantive causal Root cause and existing Artifact paths on new JRNs."""
    from tools.agent import audit_agent_brain

    errors = audit_agent_brain._validate_recent_journal_receipts(REPO_ROOT)
    assert not errors, "Journal root-cause / artifact gate failed:\n" + "\n".join(
        errors
    )


def test_architecture_and_preset_parity_across_docs_and_svg() -> None:
    """Keep architecture SVG, README, PIPELINE_ARCHITECTURE, configs README & web synced with live presets."""
    import json

    champ = json.loads(
        (REPO_ROOT / "configs/generation/champion.json").read_text(encoding="utf-8")
    )
    fast = json.loads(
        (REPO_ROOT / "configs/generation/fast.json").read_text(encoding="utf-8")
    )

    champ_total = (
        len(champ["stage1"]["models"])
        + int(bool(champ["stage2"]["decoding"].get("selection_kind_planner_path")))
        + len(champ["stage2"]["models"])
        + int(bool(champ["stage2"].get("meta_stacker_path")))
    )
    fast_total = (
        len(fast["stage1"]["models"])
        + int(bool(fast["stage2"]["decoding"].get("selection_kind_planner_path")))
        + len(fast["stage2"]["models"])
        + int(bool(fast["stage2"].get("meta_stacker_path")))
    )
    champ_bon = int(champ["stage2"]["decoding"]["selection_best_of_n"])
    fast_bon = int(fast["stage2"]["decoding"]["selection_best_of_n"])
    assert fast_bon == 1

    # Verify live ensemble-distilled KD-student lineage for Fast Stage 1 & 2B + unshared solo Stage 2A
    sha64_re = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
    fast_s1 = fast["stage1"]["models"][0]
    fast_s2 = fast["stage2"]["models"][0]
    assert sha64_re.match(str(fast_s1.get("sha256", "")))
    assert sha64_re.match(str(fast_s2.get("sha256", "")))
    assert any(
        m["path"] == fast_s1["path"] and m["sha256"] == fast_s1["sha256"]
        for m in champ["stage1"]["models"]
    )
    fast_s2_shared_with_champ = any(
        m["path"] == fast_s2["path"] and m["sha256"] == fast_s2["sha256"]
        for m in champ["stage2"]["models"]
    )
    s1_cfg = json.loads(
        (
            REPO_ROOT
            / "configs/stage1"
            / f"{pathlib.Path(fast_s1['path']).parent.name}.json"
        ).read_text(encoding="utf-8")
    )
    s2_cfg = json.loads(
        (
            REPO_ROOT
            / "configs/stage2"
            / f"{pathlib.Path(fast_s2['path']).parent.name}.json"
        ).read_text(encoding="utf-8")
    )
    assert s1_cfg["run"]["kd_teacher_probs_path"]
    assert float(s1_cfg["run"]["kd_loss_weight"]) > 0
    assert s2_cfg["run"]["kd_teacher_logits_path"]
    assert float(s2_cfg["run"]["kd_kl_weight"]) > 0
    assert (
        fast["stage2"]["decoding"]["selection_kind_planner_path"]
        != champ["stage2"]["decoding"]["selection_kind_planner_path"]
    )
    assert (
        fast["stage2"]["kind_planner_sha256"] != champ["stage2"]["kind_planner_sha256"]
    )

    def _find_distillation_overclaim(text: str) -> str | None:
        direct_re = re.compile(
            r"\b(?:"
            r"single-pass\s+champion|"
            r"single\s+take\s*\([^)]*distill(?:ed|s|ing)?|"
            r"all\s+(?:3|three)\b[^\n|.;·]*distill(?:ed|s|ing)?|"
            r"(?:3|three)\s+(?:choreography\s+)?models[^\n|.;·]*\ball\s+distill(?:ed|s|ing)?|"
            r"(?:3|three)\s+distilled\s+(?:choreography\s+)?models|"
            r"distill(?:ed|s|ing)?\s+(?:all|every|full|entire|best-of-\d+|verifier|planner)|"
            r"(?:best-of-\d+|verifier)(?:\s+\w+){0,2}\s+(?:is\s+|are\s+)?distilled"
            r")\b",
            re.IGNORECASE,
        )
        m = direct_re.search(text)
        if m:
            return m.group(0)
        # Clause-level Stage-2A check: reject any clause claiming Stage 2A is distilled
        # unless Stage 2A is explicitly qualified as solo/unshared/not-distilled.
        for clause in re.split(r"[.;|\n·]+", text):
            if not re.search(r"\bdistill(?:ed|s|ing)?\b", clause, re.IGNORECASE):
                continue
            if re.search(
                r"\b(?:stage\s*)?2a\b", clause, re.IGNORECASE
            ) and not re.search(
                r"\b(?:solo|unshared|not\s+distill(?:ed|s|ing)?|alongside\s+a\s+solo)\b",
                clause,
                re.IGNORECASE,
            ):
                return clause.strip()
        return None

    # 1. Architecture SVG <-> web/public/paper/architecture.svg parity
    svg_text = (REPO_ROOT / "resources/architecture.svg").read_text(encoding="utf-8")
    pub_svg_path = REPO_ROOT / "web/public/paper/architecture.svg"
    if pub_svg_path.is_file():
        assert pub_svg_path.read_text(encoding="utf-8") == svg_text, (
            "web/public/paper/architecture.svg drifted from resources/architecture.svg "
            "(run `npm --prefix web run sync`)"
        )
    for token in (
        f"{champ_total} choreography models",
        f"Best-of-{champ_bon}",
        f"{fast_total} choreography models",
        "Single take",
        "Distilled",
        "Stage 1 &amp; 2B",
        "Solo Stage 2A",
    ):
        assert token in svg_text, f"Missing {token!r} in resources/architecture.svg"
    assert _find_distillation_overclaim(svg_text) is None

    # 2. Root README.md parity
    readme = _read_md_text(REPO_ROOT / "README.md")
    assert "resources/architecture.svg" in readme
    assert "Two-stage PyTorch stack" not in readme, (
        "README.md still describes a stale Two-stage PyTorch stack"
    )
    for token in (
        "Two-tier PyTorch stack",
        "Stage 2A",
        f"Best-of-{champ_bon}",
        f"{champ_total} choreography models",
        f"{fast_total} choreography models",
        "ensemble-distilled Stage 1 & 2B",
        "solo Stage 2A",
        "Single take",
    ):
        assert token.lower() in readme.lower(), (
            f"README.md out of sync with live architecture/presets: missing {token!r}"
        )
    if not fast_s2_shared_with_champ:
        assert "shared ensemble-distilled stage 1 & 2b" not in readme.lower(), (
            "README.md falsely claims Stage 2B is shared with Champion"
        )
    assert _find_distillation_overclaim(readme) is None

    # 3. North-star PIPELINE_ARCHITECTURE.md & docs/research/README.md parity
    pipe_doc = _read_md_text(REPO_ROOT / "docs/research/PIPELINE_ARCHITECTURE.md")
    assert pipe_doc.startswith("# Pipeline architecture — two-tier PyTorch pipeline")
    assert "Motif v2" not in pipe_doc
    for token in (
        "Stage 2A",
        "Motif v3",
        "MetaStacker",
        f"Best-of-{champ_bon}",
        f"{champ_total} choreography models",
        f"{fast_total} choreography models",
        "configs/generation/champion.json",
        "configs/generation/fast.json",
        "ensemble-distilled Stage 1 & 2B",
    ):
        assert token.lower() in pipe_doc.lower(), (
            f"docs/research/PIPELINE_ARCHITECTURE.md missing {token!r}"
        )
    if not fast_s2_shared_with_champ:
        assert "shared ensemble-distilled stage 1 & 2b" not in pipe_doc.lower(), (
            "docs/research/PIPELINE_ARCHITECTURE.md falsely claims Stage 2B is shared with Champion"
        )
    assert _find_distillation_overclaim(pipe_doc) is None

    research_readme = _read_md_text(REPO_ROOT / "docs/research/README.md")
    assert "two-stage pure-PyTorch pipeline" not in research_readme
    assert "Stage 2A" in research_readme
    assert _find_distillation_overclaim(research_readme) is None

    # 4. configs/README.md parity
    cfg_readme = _read_md_text(REPO_ROOT / "configs/README.md")
    for token in (
        f"{champ_total} choreography models",
        f"Best-of-{champ_bon}",
        f"{fast_total} choreography models",
        "ensemble-distilled Stage 1 & 2B",
        "solo Stage 2A",
        "Single take",
    ):
        assert token.lower() in cfg_readme.lower(), (
            f"configs/README.md missing {token!r}"
        )
    if not fast_s2_shared_with_champ:
        assert "shared ensemble-distilled stage 1 & 2b" not in cfg_readme.lower(), (
            "configs/README.md falsely claims Stage 2B is shared with Champion"
        )
    assert _find_distillation_overclaim(cfg_readme) is None

    # 5. /paper interactive walkthrough parity (web/src/components/BenchmarkCharts.tsx)
    bench_tsx = (REPO_ROOT / "web/src/components/BenchmarkCharts.tsx").read_text(
        encoding="utf-8"
    )
    assert "A single shared pass generates all difficulty levels" not in bench_tsx
