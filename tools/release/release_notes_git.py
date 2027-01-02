"""Git changelog collection, conventional commit parsing, and asset discovery."""

from __future__ import annotations

import collections.abc
import dataclasses
import pathlib
import re
import subprocess

GIT_TIMEOUT_SEC: float = 30.0
DEFAULT_MAX_FALLBACK_COMMITS: int = 20
SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
STABLE_VERSION_TAG_RE = re.compile(
    r"^v(?P<major>\d{1,3})\.(?P<minor>\d+)\.(?P<patch>\d+)$"
)

CONVENTIONAL_RE = re.compile(
    r"^(?P<kind>[a-zA-Z]+)(?:\((?P<scope>[^)]+)\))?(?P<breaking>!)?:\s*(?P<desc>.+)$"
)
PRESERVE_LOWERCASE_PREFIXES: frozenset[str] = frozenset(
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
KIND_TO_CATEGORY: dict[str, str] = {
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
ASSET_SPECS: tuple[tuple[str, str, str], ...] = (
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

_SubprocessRun = collections.abc.Callable[..., subprocess.CompletedProcess[str]]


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


def run_git(
    repo_root: pathlib.Path,
    args: list[str],
    *,
    subprocess_run: _SubprocessRun | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a git command in ``repo_root`` with timeout and UTF-8 decoding.

    Args:
        repo_root: Repository working directory.
        args: Git subcommand arguments (without leading ``"git"``).
        subprocess_run: Optional ``subprocess.run`` override.

    Returns:
        Completed process capturing stdout and stderr as text.
    """
    run_fn = subprocess_run if subprocess_run is not None else subprocess.run
    return run_fn(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=GIT_TIMEOUT_SEC,
        check=False,
    )


def resolve_commit_sha(
    repo_root: pathlib.Path,
    rev: str,
    *,
    subprocess_run: _SubprocessRun | None = None,
) -> str | None:
    """Resolve a non-option git revision string to a full commit SHA.

    Args:
        repo_root: Repository directory.
        rev: Revision expression (rejects empty or dash-prefixed values).
        subprocess_run: Optional ``subprocess.run`` override.

    Returns:
        Resolved 40-character SHA, or ``None`` if invalid or unknown.
    """
    if not rev or rev.startswith("-"):
        return None
    res = run_git(
        repo_root,
        ["rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"],
        subprocess_run=subprocess_run,
    )
    if res.returncode != 0:
        return None
    return res.stdout.strip() or None


def is_ancestor(
    repo_root: pathlib.Path,
    ancestor: str,
    descendant: str,
    *,
    subprocess_run: _SubprocessRun | None = None,
) -> bool:
    """Return ``True`` when ``ancestor`` is an ancestor of ``descendant``.

    Args:
        repo_root: Repository directory.
        ancestor: Candidate ancestor commit SHA.
        descendant: Candidate descendant commit SHA.
        subprocess_run: Optional ``subprocess.run`` override.

    Returns:
        ``True`` if git reports ``ancestor`` is reachable from ``descendant``.
    """
    res = run_git(
        repo_root,
        ["merge-base", "--is-ancestor", "--", ancestor, descendant],
        subprocess_run=subprocess_run,
    )
    return res.returncode == 0


def read_git_log(
    repo_root: pathlib.Path,
    log_args: list[str],
    *,
    subprocess_run: _SubprocessRun | None = None,
) -> list[CommitEntry]:
    """Read non-merge commit entries from ``git log`` with ``log_args``.

    Args:
        repo_root: Repository directory.
        log_args: Additional arguments passed to ``git log``.
        subprocess_run: Optional ``subprocess.run`` override.

    Returns:
        List of parsed :class:`CommitEntry` objects (empty on git error).
    """
    res = run_git(
        repo_root,
        ["log", "--no-merges", "--format=%H%x1f%h%x1f%s", *log_args],
        subprocess_run=subprocess_run,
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
        and first_word not in PRESERVE_LOWERCASE_PREFIXES
    ):
        return collapsed[0].upper() + collapsed[1:]
    return collapsed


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
    match = CONVENTIONAL_RE.match(cleaned)
    if match is None:
        return "other", "", _clean_description(cleaned)
    kind = match.group("kind").lower()
    scope = (match.group("scope") or "").strip()
    breaking = bool(match.group("breaking"))
    desc = _clean_description(match.group("desc"))
    if breaking:
        return "breaking", scope, desc
    return KIND_TO_CATEGORY.get(kind, "other"), scope, desc


def find_previous_stable_tag(
    repo_root: pathlib.Path,
    resolved_target: str,
    *,
    subprocess_run: _SubprocessRun | None = None,
) -> tuple[str, str] | None:
    """Return ``(tag_name, commit_sha)`` for the newest prior ``vX.Y.Z`` ancestor tag.

    Args:
        repo_root: Repository directory.
        resolved_target: Full commit SHA being released.
        subprocess_run: Optional ``subprocess.run`` override.

    Returns:
        Tuple ``(tag_name, commit_sha)``, or ``None`` if no prior ancestor tag exists.
    """
    res = run_git(
        repo_root,
        [
            "for-each-ref",
            "--format=%(refname:short)%09%(*objectname)%09%(objectname)",
            "refs/tags",
        ],
        subprocess_run=subprocess_run,
    )
    if res.returncode != 0:
        return None
    candidates: list[tuple[tuple[int, int, int], str, str]] = []
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        tag_name, peeled_sha, obj_sha = (p.strip() for p in parts)
        match = STABLE_VERSION_TAG_RE.fullmatch(tag_name)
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
        if is_ancestor(
            repo_root, commit_sha, resolved_target, subprocess_run=subprocess_run
        ):
            return tag_name, commit_sha
    return None


def collect_commits_for_release(
    repo_root: pathlib.Path,
    *,
    channel: str,
    target_sha: str,
    max_fallback_commits: int = DEFAULT_MAX_FALLBACK_COMMITS,
    subprocess_run: _SubprocessRun | None = None,
) -> tuple[list[CommitEntry], str | None, str]:
    """Collect commit entries and changelog range summary for a release channel.

    Args:
        repo_root: Repository directory.
        channel: Release channel (``"stable"`` or ``"nightly"``).
        target_sha: Target commit SHA or git revision.
        max_fallback_commits: Max recent commits when no prior ancestor tag exists.
        subprocess_run: Optional ``subprocess.run`` override.

    Returns:
        Tuple ``(commits, compare_base_sha, range_summary)``.
    """
    resolved_target = resolve_commit_sha(
        repo_root, target_sha, subprocess_run=subprocess_run
    )
    effective_target = resolved_target or target_sha
    short_target = effective_target[:7]

    if resolved_target is None:
        return (
            [],
            None,
            f"Recent changes included in `{short_target}`.",
        )

    if channel == "nightly":
        prev_sha = resolve_commit_sha(
            repo_root, "refs/tags/nightly", subprocess_run=subprocess_run
        )
        if prev_sha is not None and prev_sha == resolved_target:
            return (
                [],
                None,
                f"Rebuilt release assets for `{short_target}` "
                "(no new commits since the previous `nightly` build).",
            )
        if prev_sha is not None and is_ancestor(
            repo_root, prev_sha, resolved_target, subprocess_run=subprocess_run
        ):
            commits = read_git_log(
                repo_root,
                ["--end-of-options", f"{prev_sha}..{resolved_target}"],
                subprocess_run=subprocess_run,
            )
            return (
                commits,
                prev_sha,
                f"Changes since previous `nightly` (`{prev_sha[:7]}`).",
            )
        prev_stable = find_previous_stable_tag(
            repo_root, resolved_target, subprocess_run=subprocess_run
        )
        if prev_stable is not None:
            stable_tag, stable_sha = prev_stable
            commits = read_git_log(
                repo_root,
                ["--end-of-options", f"{stable_sha}..{resolved_target}"],
                subprocess_run=subprocess_run,
            )
            return (
                commits,
                stable_sha,
                f"Changes ahead of `{stable_tag}` (`{stable_sha[:7]}`).",
            )
        legacy_stable = resolve_commit_sha(
            repo_root, "refs/tags/stable", subprocess_run=subprocess_run
        )
        if (
            legacy_stable is not None
            and legacy_stable != resolved_target
            and is_ancestor(
                repo_root,
                legacy_stable,
                resolved_target,
                subprocess_run=subprocess_run,
            )
        ):
            commits = read_git_log(
                repo_root,
                ["--end-of-options", f"{legacy_stable}..{resolved_target}"],
                subprocess_run=subprocess_run,
            )
            return (
                commits,
                legacy_stable,
                f"Changes ahead of `stable` (`{legacy_stable[:7]}`).",
            )
    else:
        prev_stable = find_previous_stable_tag(
            repo_root, resolved_target, subprocess_run=subprocess_run
        )
        if prev_stable is not None:
            prev_tag, prev_sha = prev_stable
            commits = read_git_log(
                repo_root,
                ["--end-of-options", f"{prev_sha}..{resolved_target}"],
                subprocess_run=subprocess_run,
            )
            return (
                commits,
                prev_sha,
                f"Changes since `{prev_tag}` (`{prev_sha[:7]}`).",
            )
        legacy_stable = resolve_commit_sha(
            repo_root, "refs/tags/stable", subprocess_run=subprocess_run
        )
        if legacy_stable is not None and legacy_stable == resolved_target:
            return (
                [],
                None,
                f"Rebuilt release assets for `{short_target}` "
                "(no new commits since the previous `stable` build).",
            )
        if legacy_stable is not None and is_ancestor(
            repo_root,
            legacy_stable,
            resolved_target,
            subprocess_run=subprocess_run,
        ):
            commits = read_git_log(
                repo_root,
                ["--end-of-options", f"{legacy_stable}..{resolved_target}"],
                subprocess_run=subprocess_run,
            )
            return (
                commits,
                legacy_stable,
                f"Changes since previous `stable` (`{legacy_stable[:7]}`).",
            )

    commits = read_git_log(
        repo_root,
        [
            f"-n{max(1, int(max_fallback_commits))}",
            "--end-of-options",
            resolved_target,
        ],
        subprocess_run=subprocess_run,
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
    for label, pattern, sha_suffix in ASSET_SPECS:
        filename = pattern.format(suffix=suffix)
        artifact_path = assets_dir / filename
        if not artifact_path.is_file():
            continue
        sha_path = artifact_path.with_suffix(sha_suffix)
        sha256 = ""
        if sha_path.is_file():
            tokens = sha_path.read_text(encoding="utf-8").strip().split()
            if tokens and SHA256_HEX_RE.fullmatch(tokens[0]):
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


__all__ = [
    "ASSET_SPECS",
    "AssetEntry",
    "CONVENTIONAL_RE",
    "CommitEntry",
    "DEFAULT_MAX_FALLBACK_COMMITS",
    "GIT_TIMEOUT_SEC",
    "KIND_TO_CATEGORY",
    "PRESERVE_LOWERCASE_PREFIXES",
    "SHA256_HEX_RE",
    "STABLE_VERSION_TAG_RE",
    "collect_commits_for_release",
    "collect_release_assets",
    "find_previous_stable_tag",
    "is_ancestor",
    "parse_conventional_commit",
    "read_git_log",
    "resolve_commit_sha",
    "run_git",
]
