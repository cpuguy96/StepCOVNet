"""Generate formatted Markdown release notes and changelogs for desktop releases."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import html
import pathlib
import re
import subprocess

from tools.release import ms_store_payload

_BYTES_PER_MIB: float = 1024.0 * 1024.0
_GIT_TIMEOUT_SEC: float = 30.0
_DEFAULT_MAX_FALLBACK_COMMITS: int = 20
_DEFAULT_MAX_LISTED_COMMITS: int = 50
_DEFAULT_REPO: str = "cpuguy96/StepCOVNet"
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_STABLE_VERSION_TAG_RE = re.compile(
    r"^v(?P<major>\d{1,3})\.(?P<minor>\d+)\.(?P<patch>\d+)$"
)

_CONVENTIONAL_RE = re.compile(
    r"^(?P<kind>[a-zA-Z]+)(?:\((?P<scope>[^)]+)\))?(?P<breaking>!)?:\s*(?P<desc>.+)$"
)
_PRESERVE_LOWERCASE_PREFIXES: frozenset[str] = frozenset(
    {
        "uv",
        "pip",
        "ci",
        "npm",
        "pyright",
        "ruff",
        "pytest",
        "onnx",
        "stepcov.net",
        "pyproject.toml",
    }
)
_CATEGORY_ORDER: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("perf", "Performance"),
    ("fix", "Bug Fixes"),
    ("docs", "Documentation"),
    ("maintenance", "Maintenance & CI"),
    ("other", "Other Changes"),
)
_KIND_TO_CATEGORY: dict[str, str] = {
    "feat": "feat",
    "perf": "perf",
    "fix": "fix",
    "docs": "docs",
    "refactor": "maintenance",
    "build": "maintenance",
    "ci": "maintenance",
    "chore": "maintenance",
    "test": "maintenance",
    "style": "maintenance",
}
_ASSET_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "Windows (x64) Microsoft Store MSIX",
        "StepCOVNet{suffix}-windows-x64.msix",
        ".msix.sha256",
    ),
    (
        "Windows (x64) Installer",
        "StepCOVNet-Setup{suffix}-windows-x64.exe",
        ".exe.sha256",
    ),
    (
        "macOS (Apple Silicon) Disk Image",
        "StepCOVNet{suffix}-macos-arm64.dmg",
        ".dmg.sha256",
    ),
    (
        "Linux (x86_64) AppImage",
        "StepCOVNet{suffix}-x86_64.AppImage",
        ".AppImage.sha256",
    ),
    (
        "Windows (x64) Portable ZIP",
        "StepCOVNet-Portable{suffix}-windows-x64.zip",
        ".zip.sha256",
    ),
    (
        "macOS (Apple Silicon) Portable ZIP",
        "StepCOVNet-Portable{suffix}-macos-arm64.zip",
        ".zip.sha256",
    ),
    (
        "Linux (x64) Portable ZIP",
        "StepCOVNet-Portable{suffix}-linux-x64.zip",
        ".zip.sha256",
    ),
)


@dataclasses.dataclass(frozen=True)
class CommitEntry:
    """Single git commit summary included in release notes.

    Attributes:
        sha: Full 40-character commit SHA.
        short_sha: Abbreviated 7-character commit SHA.
        subject: Single-line commit subject.
    """

    sha: str
    short_sha: str
    subject: str


@dataclasses.dataclass(frozen=True)
class AssetEntry:
    """Release artifact metadata rendered in the Downloads table.

    Attributes:
        platform_label: Human-readable platform display name.
        filename: Artifact filename attached to the GitHub Release.
        size_bytes: Artifact size in bytes.
        sha256: Lowercase 64-character hex SHA-256 digest (or empty if absent).
    """

    platform_label: str
    filename: str
    size_bytes: int
    sha256: str


def _run_git(
    repo_root: pathlib.Path, args: list[str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_GIT_TIMEOUT_SEC,
        check=False,
    )


def _resolve_commit_sha(repo_root: pathlib.Path, rev: str) -> str | None:
    if not rev or rev.startswith("-"):
        return None
    res = _run_git(repo_root, ["rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"])
    if res.returncode != 0:
        return None
    return res.stdout.strip() or None


def _is_ancestor(repo_root: pathlib.Path, ancestor: str, descendant: str) -> bool:
    res = _run_git(
        repo_root,
        ["merge-base", "--is-ancestor", "--", ancestor, descendant],
    )
    return res.returncode == 0


def _read_git_log(repo_root: pathlib.Path, log_args: list[str]) -> list[CommitEntry]:
    res = _run_git(
        repo_root,
        ["log", "--no-merges", "--format=%H%x1f%h%x1f%s", *log_args],
    )
    if res.returncode != 0:
        return []
    entries: list[CommitEntry] = []
    for line in res.stdout.split("\n"):
        if not line:
            continue
        parts = line.split("\x1f", 2)
        if len(parts) != 3:
            continue
        full_sha, _short_sha, subject = (p.strip() for p in parts)
        if full_sha and subject:
            entries.append(
                CommitEntry(
                    sha=full_sha,
                    short_sha=full_sha[:7],
                    subject=subject,
                )
            )
    return entries


def _clean_description(raw_desc: str) -> str:
    collapsed = " ".join(raw_desc.split())
    if not collapsed:
        return ""
    first_token = collapsed.split(" ", 1)[0]
    first_word = first_token.rstrip(":,.;!?")
    if (
        first_word.isascii()
        and first_word.isalpha()
        and first_word.islower()
        and first_word not in _PRESERVE_LOWERCASE_PREFIXES
    ):
        return collapsed[0].upper() + collapsed[1:]
    return collapsed


def _escape_md_inline(text: str) -> str:
    return html.escape(text, quote=False)


def parse_conventional_commit(subject: str) -> tuple[str, str, str]:
    """Classify a commit subject into ``(category_key, scope, description)``.

    Args:
        subject: Single-line git commit subject.

    Returns:
        Tuple ``(category_key, scope, cleaned_description)`` where
        ``category_key`` is one of ``breaking``, ``feat``, ``perf``, ``fix``,
        ``docs``, ``maintenance``, or ``other``.
    """
    cleaned = " ".join(subject.split())
    match = _CONVENTIONAL_RE.match(cleaned)
    if match is None:
        return "other", "", _clean_description(cleaned)
    kind = match.group("kind").lower()
    scope = (match.group("scope") or "").strip()
    breaking = bool(match.group("breaking"))
    desc = _clean_description(match.group("desc"))
    if breaking:
        return "breaking", scope, desc
    return _KIND_TO_CATEGORY.get(kind, "other"), scope, desc


def _find_previous_stable_tag(
    repo_root: pathlib.Path,
    resolved_target: str,
) -> tuple[str, str] | None:
    """Return ``(tag_name, commit_sha)`` for the newest prior ``vX.Y.Z`` ancestor tag."""
    res = _run_git(
        repo_root,
        [
            "for-each-ref",
            "--format=%(refname:short)%09%(*objectname)%09%(objectname)",
            "refs/tags",
        ],
    )
    if res.returncode != 0:
        return None
    candidates: list[tuple[tuple[int, int, int], str, str]] = []
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        tag_name, peeled_sha, obj_sha = (p.strip() for p in parts)
        match = _STABLE_VERSION_TAG_RE.fullmatch(tag_name)
        commit_sha = peeled_sha or obj_sha
        if match is None or not commit_sha or commit_sha == resolved_target:
            continue
        semver = (
            int(match.group("major")),
            int(match.group("minor")),
            int(match.group("patch")),
        )
        candidates.append((semver, tag_name, commit_sha))
    for _semver, tag_name, commit_sha in sorted(candidates, reverse=True):
        if _is_ancestor(repo_root, commit_sha, resolved_target):
            return tag_name, commit_sha
    return None


def collect_commits_for_release(
    repo_root: pathlib.Path,
    *,
    channel: str,
    target_sha: str,
    max_fallback_commits: int = _DEFAULT_MAX_FALLBACK_COMMITS,
) -> tuple[list[CommitEntry], str | None, str]:
    """Collect commit entries and changelog range summary for a release channel."""
    resolved_target = _resolve_commit_sha(repo_root, target_sha)
    effective_target = resolved_target or target_sha
    short_target = effective_target[:7]

    if resolved_target is None:
        return (
            [],
            None,
            f"Recent changes included in `{short_target}`.",
        )

    if channel == "nightly":
        prev_sha = _resolve_commit_sha(repo_root, "refs/tags/nightly")
        if prev_sha is not None and prev_sha == resolved_target:
            return (
                [],
                None,
                f"Rebuilt release assets for `{short_target}` (no new commits since the previous `nightly` build).",
            )
        if prev_sha is not None and _is_ancestor(repo_root, prev_sha, resolved_target):
            commits = _read_git_log(
                repo_root, ["--end-of-options", f"{prev_sha}..{resolved_target}"]
            )
            return (
                commits,
                prev_sha,
                f"Changes since previous `nightly` (`{prev_sha[:7]}`).",
            )
        prev_stable = _find_previous_stable_tag(repo_root, resolved_target)
        if prev_stable is not None:
            stable_tag, stable_sha = prev_stable
            commits = _read_git_log(
                repo_root, ["--end-of-options", f"{stable_sha}..{resolved_target}"]
            )
            return (
                commits,
                stable_sha,
                f"Changes ahead of `{stable_tag}` (`{stable_sha[:7]}`).",
            )
        legacy_stable = _resolve_commit_sha(repo_root, "refs/tags/stable")
        if (
            legacy_stable is not None
            and legacy_stable != resolved_target
            and _is_ancestor(repo_root, legacy_stable, resolved_target)
        ):
            commits = _read_git_log(
                repo_root, ["--end-of-options", f"{legacy_stable}..{resolved_target}"]
            )
            return (
                commits,
                legacy_stable,
                f"Changes ahead of `stable` (`{legacy_stable[:7]}`).",
            )
    else:
        prev_stable = _find_previous_stable_tag(repo_root, resolved_target)
        if prev_stable is not None:
            prev_tag, prev_sha = prev_stable
            commits = _read_git_log(
                repo_root, ["--end-of-options", f"{prev_sha}..{resolved_target}"]
            )
            return (
                commits,
                prev_sha,
                f"Changes since `{prev_tag}` (`{prev_sha[:7]}`).",
            )
        legacy_stable = _resolve_commit_sha(repo_root, "refs/tags/stable")
        if legacy_stable is not None and legacy_stable == resolved_target:
            return (
                [],
                None,
                f"Rebuilt release assets for `{short_target}` (no new commits since the previous `stable` build).",
            )
        if legacy_stable is not None and _is_ancestor(
            repo_root, legacy_stable, resolved_target
        ):
            commits = _read_git_log(
                repo_root, ["--end-of-options", f"{legacy_stable}..{resolved_target}"]
            )
            return (
                commits,
                legacy_stable,
                f"Changes since previous `stable` (`{legacy_stable[:7]}`).",
            )

    commits = _read_git_log(
        repo_root,
        [f"-n{max(1, int(max_fallback_commits))}", "--end-of-options", resolved_target],
    )
    return (
        commits,
        None,
        f"Recent changes included in `{short_target}`.",
    )


def collect_release_assets(
    assets_dir: pathlib.Path,
    *,
    channel: str,
) -> list[AssetEntry]:
    """Read staged release artifacts and their validated ``.sha256`` files.

    Args:
        assets_dir: Directory containing channel-named installers, archives, and
            companion ``.sha256`` files.
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        Ordered list of :class:`AssetEntry` records for artifacts present on disk.
    """
    suffix = "-nightly" if channel == "nightly" else ""
    assets: list[AssetEntry] = []
    for label, pattern, sha_suffix in _ASSET_SPECS:
        filename = pattern.format(suffix=suffix)
        artifact_path = assets_dir / filename
        if not artifact_path.is_file():
            continue
        sha_path = artifact_path.with_suffix(sha_suffix)
        sha256 = ""
        if sha_path.is_file():
            tokens = sha_path.read_text(encoding="utf-8").strip().split()
            if tokens and _SHA256_HEX_RE.fullmatch(tokens[0]):
                sha256 = tokens[0].lower()
        assets.append(
            AssetEntry(
                platform_label=label,
                filename=filename,
                size_bytes=artifact_path.stat().st_size,
                sha256=sha256,
            )
        )
    return assets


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
            "Scheduled daily at 06:00 UTC when desktop or package files change and CI is green."
        )
    else:
        lines.append(f"## StepCOVNet Desktop `{version}`")
        lines.append("")
        lines.append(
            f"Stable desktop installers and portable bundles built from `{target_branch}` ({commit_link})."
        )

    suffix = "-nightly" if channel == "nightly" else ""
    lines.extend(
        [
            "",
            f"> **Quick Start:** On **Windows**, run `StepCOVNet-Setup{suffix}-windows-x64.exe` "
            "(no unzipping or admin rights required). On **macOS**, open "
            f"`StepCOVNet{suffix}-macos-arm64.dmg` and drag **StepCOVNet.app** into **Applications**. "
            f"On **Linux**, make `StepCOVNet{suffix}-x86_64.AppImage` executable (`chmod +x`) and run it "
            "(self-contained offline CPU runtime; opt into NVIDIA GPU acceleration via `--gpu` or Models). "
            "On Windows and macOS, first launch sets up an isolated Python 3.13 + CPU runtime once "
            "(optional NVIDIA GPU acceleration can be enabled during setup or in Models); future app updates "
            "apply in seconds without re-downloading PyTorch, and subsequent launches run 100% offline.",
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
                f"| {asset.platform_label} | [`{asset.filename}`]({dl_url}) | {size_mib} | {sha_cell} |"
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
                f"_…and {omitted_count} additional commit(s) (see Full Changelog below)._",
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
        help="Optional directory holding staged channel installers, zips, and .sha256 files.",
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
        help="Optional Store listing JSON file supplying curated '### Highlights' for stable releases.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write Markdown notes to this file instead of stdout.",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for generating GitHub Release notes."""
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
