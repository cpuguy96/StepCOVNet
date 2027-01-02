"""Generate formatted Markdown release notes and changelogs for desktop releases."""

from __future__ import annotations

import argparse
import collections.abc
import html
import pathlib
import subprocess

from tools.release import ms_store_payload, release_notes_git

_BYTES_PER_MIB: float = 1024.0 * 1024.0
_GIT_TIMEOUT_SEC = release_notes_git.GIT_TIMEOUT_SEC
_DEFAULT_MAX_FALLBACK_COMMITS = release_notes_git.DEFAULT_MAX_FALLBACK_COMMITS
_DEFAULT_MAX_LISTED_COMMITS: int = 50
_DEFAULT_REPO: str = "cpuguy96/StepCOVNet"
_SHA256_HEX_RE = release_notes_git.SHA256_HEX_RE
_STABLE_VERSION_TAG_RE = release_notes_git.STABLE_VERSION_TAG_RE
_CONVENTIONAL_RE = release_notes_git.CONVENTIONAL_RE
_PRESERVE_LOWERCASE_PREFIXES = release_notes_git.PRESERVE_LOWERCASE_PREFIXES
_KIND_TO_CATEGORY = release_notes_git.KIND_TO_CATEGORY
_ASSET_SPECS = release_notes_git.ASSET_SPECS

_CATEGORY_ORDER: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("perf", "Performance"),
    ("fix", "Bug Fixes"),
    ("docs", "Documentation"),
    ("maintenance", "Maintenance & CI"),
    ("other", "Other Changes"),
)

CommitEntry = release_notes_git.CommitEntry
AssetEntry = release_notes_git.AssetEntry
parse_conventional_commit = release_notes_git.parse_conventional_commit
collect_release_assets = release_notes_git.collect_release_assets


def _resolve_commit_sha(repo_root: pathlib.Path, rev: str) -> str | None:
    return release_notes_git.resolve_commit_sha(
        repo_root, rev, subprocess_run=subprocess.run
    )


def _read_git_log(repo_root: pathlib.Path, log_args: list[str]) -> list[CommitEntry]:
    return release_notes_git.read_git_log(
        repo_root, log_args, subprocess_run=subprocess.run
    )


def _find_previous_stable_tag(
    repo_root: pathlib.Path,
    resolved_target: str,
) -> tuple[str, str] | None:
    return release_notes_git.find_previous_stable_tag(
        repo_root, resolved_target, subprocess_run=subprocess.run
    )


def collect_commits_for_release(
    repo_root: pathlib.Path,
    *,
    channel: str,
    target_sha: str,
    max_fallback_commits: int = _DEFAULT_MAX_FALLBACK_COMMITS,
) -> tuple[list[CommitEntry], str | None, str]:
    """Collect commit entries and changelog range summary for a release channel.

    Args:
        repo_root: Repository directory.
        channel: Release channel (``"stable"`` or ``"nightly"``).
        target_sha: Target commit SHA or git revision.
        max_fallback_commits: Max recent commits when no prior ancestor tag exists.

    Returns:
        Tuple ``(commits, compare_base_sha, range_summary)``.
    """
    return release_notes_git.collect_commits_for_release(
        repo_root,
        channel=channel,
        target_sha=target_sha,
        max_fallback_commits=max_fallback_commits,
        subprocess_run=subprocess.run,
    )


def _escape_md_inline(text: str) -> str:
    return html.escape(text, quote=False)


def render_release_notes(
    *,
    channel: str,
    version: str,
    target_sha: str,
    target_branch: str,
    repo: str,
    assets: collections.abc.Sequence[AssetEntry],
    commits: collections.abc.Sequence[CommitEntry],
    compare_base_sha: str | None,
    range_summary: str,
    highlights: str = "",
    max_listed_commits: int = _DEFAULT_MAX_LISTED_COMMITS,
) -> str:
    """Render structured, human-readable GitHub Release Markdown notes.

    Args:
        channel: Release channel (``"stable"`` or ``"nightly"``).
        version: Package version string (e.g. ``"2.1.0"``).
        target_sha: Full commit SHA being released.
        target_branch: Branch name (e.g. ``"master"``).
        repo: GitHub ``owner/repo`` slug for commit and compare links.
        assets: Ordered release artifact metadata entries.
        commits: Commit entries to summarize by category.
        compare_base_sha: Optional base commit SHA for the Full Changelog link.
        range_summary: One-line description of the commit range.
        highlights: Optional curated release highlights Markdown block.
        max_listed_commits: Maximum commits listed before truncating with a note.

    Returns:
        Formatted GitHub Flavored Markdown release notes string.
    """
    short_sha = target_sha[:7]
    clean_ver = str(version).strip()
    rel_tag = (
        "nightly"
        if channel == "nightly"
        else (clean_ver if clean_ver.startswith("v") else f"v{clean_ver}")
    )
    repo_url = f"https://github.com/{repo}"
    commit_link = f"[`{short_sha}`]({repo_url}/commit/{target_sha})"

    lines: list[str] = []
    if channel == "nightly":
        lines.append(f"## StepCOVNet Nightly (`{version}` · `{short_sha}`)")
        lines.append("")
        lines.append(
            f"Pre-release desktop build from `{target_branch}` ({commit_link}). "
            "Scheduled daily at 06:00 UTC when desktop or package files change "
            "and CI is green."
        )
    else:
        lines.append(f"## StepCOVNet Desktop `{version}`")
        lines.append("")
        lines.append(
            f"Stable desktop installers and portable bundles built from "
            f"`{target_branch}` ({commit_link})."
        )

    suffix = "-nightly" if channel == "nightly" else ""
    lines.extend(
        [
            "",
            f"> **Quick Start:** On **Windows**, run "
            f"`StepCOVNet-Setup{suffix}-windows-x64.exe` "
            "(no unzipping or admin rights required). On **macOS**, open "
            f"`StepCOVNet{suffix}-macos-arm64.dmg` and drag **StepCOVNet.app** "
            "into **Applications**. On **Linux**, make "
            f"`StepCOVNet{suffix}-x86_64.AppImage` executable (`chmod +x`) and "
            "run it (self-contained offline CPU runtime; opt into NVIDIA GPU "
            "acceleration via `--gpu` or Models). On Windows and macOS, first "
            "launch sets up an isolated Python 3.13 + CPU runtime once "
            "(optional NVIDIA GPU acceleration can be enabled during setup or "
            "in Models); future app updates apply in seconds without "
            "re-downloading PyTorch, and subsequent launches run 100% offline.",
        ]
    )

    clean_highlights = str(highlights or "").strip()
    if clean_highlights:
        lines.extend(["", "### Highlights", "", clean_highlights])

    if assets:
        lines.extend(
            [
                "",
                "### Downloads",
                "",
                "| Platform | File | Size | SHA-256 |",
                "| --- | --- | ---: | --- |",
            ]
        )
        for asset in assets:
            size_mib = f"{asset.size_bytes / _BYTES_PER_MIB:.2f} MiB"
            dl_url = f"{repo_url}/releases/download/{rel_tag}/{asset.filename}"
            sha_cell = f"`{asset.sha256[:12]}…`" if asset.sha256 else "—"
            lines.append(
                f"| {asset.platform_label} | [`{asset.filename}`]({dl_url}) | "
                f"{size_mib} | {sha_cell} |"
            )
        lines.extend(
            [
                "",
                "Full SHA-256 checksums are attached alongside each file (`.sha256`).",
            ]
        )

    lines.extend(["", "### Summary of Changes", "", range_summary])

    limited_commits = list(commits[: max(1, int(max_listed_commits))])
    omitted_count = max(0, len(commits) - len(limited_commits))
    grouped: dict[str, list[str]] = {key: [] for key, _ in _CATEGORY_ORDER}
    for entry in limited_commits:
        category, scope, desc = parse_conventional_commit(entry.subject)
        safe_desc = _escape_md_inline(desc)
        sha_md = f"[`{entry.short_sha}`]({repo_url}/commit/{entry.sha})"
        if scope:
            bullet = f"- **{_escape_md_inline(scope)}:** {safe_desc} ({sha_md})"
        else:
            bullet = f"- {safe_desc} ({sha_md})"
        grouped[category].append(bullet)

    for key, heading in _CATEGORY_ORDER:
        items = grouped[key]
        if not items:
            continue
        lines.extend(["", f"#### {heading}", "", *items])

    if omitted_count > 0:
        lines.extend(
            [
                "",
                f"_…and {omitted_count} additional commit(s) "
                "(see Full Changelog below)._",
            ]
        )

    if compare_base_sha:
        prev_short = compare_base_sha[:7]
        compare_url = f"{repo_url}/compare/{compare_base_sha}...{target_sha}"
        lines.extend(
            [
                "",
                f"**Full Changelog:** [`{prev_short}...{short_sha}`]({compare_url})",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``tools.release.release_notes``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Generate formatted GitHub Release Markdown notes with changelog."
    )
    parser.add_argument(
        "--channel",
        required=True,
        choices=("stable", "nightly"),
        help="Release channel ('stable' or 'nightly').",
    )
    parser.add_argument(
        "--version",
        required=True,
        help="StepCOVNet package version (e.g. 2.1.0).",
    )
    parser.add_argument(
        "--target-sha",
        required=True,
        help="Target commit SHA or rev being released.",
    )
    parser.add_argument(
        "--target-branch",
        default="master",
        help="Branch name shown in release header (default: master).",
    )
    parser.add_argument(
        "--repo",
        default=_DEFAULT_REPO,
        help=f"GitHub owner/repo slug (default: {_DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Path to the git repository root (default: current directory).",
    )
    parser.add_argument(
        "--assets-dir",
        default=None,
        help=(
            "Optional directory holding staged channel installers, zips, "
            "and .sha256 files."
        ),
    )
    parser.add_argument(
        "--max-fallback-commits",
        type=int,
        default=_DEFAULT_MAX_FALLBACK_COMMITS,
        help="Max recent commits when no previous tag exists.",
    )
    parser.add_argument(
        "--store-listing",
        default=None,
        help=(
            "Optional Store listing JSON file supplying curated "
            "'### Highlights' for stable releases."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write Markdown notes to this file instead of stdout.",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for generating GitHub Release notes.

    Args:
        argv: Optional CLI argument sequence (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` on success).
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    repo_root = pathlib.Path(args.repo_root).resolve()
    resolved_sha = _resolve_commit_sha(repo_root, str(args.target_sha)) or str(
        args.target_sha
    )
    commits, compare_base, range_summary = collect_commits_for_release(
        repo_root,
        channel=str(args.channel),
        target_sha=resolved_sha,
        max_fallback_commits=int(args.max_fallback_commits),
    )
    assets = (
        collect_release_assets(
            pathlib.Path(args.assets_dir).resolve(),
            channel=str(args.channel),
        )
        if args.assets_dir
        else []
    )
    highlights = ""
    if args.store_listing and str(args.channel) == "stable":
        listing_path = pathlib.Path(args.store_listing)
        if listing_path.is_file():
            highlights = ms_store_payload.load_store_listing(
                listing_path, version=str(args.version)
            ).release_notes
    notes = render_release_notes(
        channel=str(args.channel),
        version=str(args.version),
        target_sha=resolved_sha,
        target_branch=str(args.target_branch),
        repo=str(args.repo),
        assets=assets,
        commits=commits,
        compare_base_sha=compare_base,
        range_summary=range_summary,
        highlights=highlights,
    )
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(notes, encoding="utf-8")
    else:
        print(notes, end="")
    return 0


__all__ = [
    "AssetEntry",
    "CommitEntry",
    "build_parser",
    "collect_commits_for_release",
    "collect_release_assets",
    "main",
    "parse_conventional_commit",
    "render_release_notes",
]


if __name__ == "__main__":
    raise SystemExit(main())
