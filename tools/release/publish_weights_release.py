"""Publish verified generation preset checkpoints to a GitHub Release."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import json
import pathlib
import shutil
import subprocess
import tempfile
import uuid

from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.generator import preset_loading, preset_sync, presets
from tools.release import license_compliance, sync_generation_models

DEFAULT_WEIGHTS_TAG: str = "weights"
DEFAULT_REPO: str = "cpuguy96/StepCOVNet"
_GH_TIMEOUT_SEC: float = 1800.0


@dataclasses.dataclass(frozen=True)
class StagedWeightAsset:
    """Single verified checkpoint staged for GitHub Release upload.

    Attributes:
        rel_path: Repo-relative POSIX checkpoint path from preset manifests.
        asset_name: Flattened GitHub Release asset filename.
        source_path: Resolved local ``.pt`` source path.
        sha256: Verified lowercase 64-character hex SHA-256 digest.
        size_bytes: Checkpoint file size in bytes.
        presets: Preset names referencing this checkpoint.
    """

    rel_path: str
    asset_name: str
    source_path: pathlib.Path
    sha256: str
    size_bytes: int
    presets: tuple[str, ...]


def resolve_gh_binary(explicit: str | None = None) -> str:
    """Locate ``gh`` (or WSL Windows ``gh.exe``) executable.

    Args:
        explicit: Optional explicit path or executable name.

    Returns:
        Resolved executable path string.

    Raises:
        FileNotFoundError: If no GitHub CLI binary is available.
    """
    if explicit:
        found = shutil.which(explicit)
        if found:
            return found
        cand = pathlib.Path(explicit)
        if cand.is_file():
            return str(cand)
        raise FileNotFoundError(f"gh CLI binary not found: {explicit}")

    for name in ("gh", "gh.exe"):
        found = shutil.which(name)
        if found:
            return found
    win_default = pathlib.Path("/mnt/c/Program Files/GitHub CLI/gh.exe")
    if win_default.is_file():
        return str(win_default)
    raise FileNotFoundError(
        "GitHub CLI (gh / gh.exe) not found on PATH. Install GitHub CLI first."
    )


def collect_verified_weight_assets(
    *,
    repo_root: pathlib.Path,
    preset_names: collections.abc.Sequence[str] | None = None,
) -> list[StagedWeightAsset]:
    """Collect and SHA-256 verify all local checkpoints for ``preset_names``.

    Args:
        repo_root: StepCOVNet repository root containing ``configs/generation``
            and ``models/release``.
        preset_names: Optional preset names (defaults to all presets).

    Returns:
        Sorted list of verified :class:`StagedWeightAsset` descriptors.

    Raises:
        ValueError: If any required checkpoint is missing, unhashed, or fails SHA-256.
    """
    presets_dir = presets.get_default_presets_dir(repo_root)
    entries = sync_generation_models.collect_preset_checkpoints(
        preset_names, presets_dir=presets_dir
    )
    results = sync_generation_models.verify_local_checkpoints(
        entries, repo_root=repo_root, check_sha256=True
    )
    problems = [
        f"{item.entry.rel_path}: {item.status}"
        for item in results
        if item.status != "OK" or not item.entry.sha256
    ]
    if problems:
        raise ValueError(
            "Cannot publish unverified or missing preset checkpoints:\n  "
            + "\n  ".join(problems)
        )

    assets: list[StagedWeightAsset] = []
    seen_names: set[str] = set()
    for item in results:
        asset_name = desktop_launch.github_release_asset_name(item.entry.rel_path)
        if asset_name in seen_names:
            raise ValueError(f"Duplicate flattened asset name: {asset_name}")
        seen_names.add(asset_name)
        assets.append(
            StagedWeightAsset(
                rel_path=item.entry.rel_path,
                asset_name=asset_name,
                source_path=(repo_root / item.entry.rel_path).resolve(),
                sha256=item.entry.sha256,
                size_bytes=item.size_bytes,
                presets=item.entry.presets,
            )
        )
    return assets


def stage_assets_for_upload(
    assets: collections.abc.Sequence[StagedWeightAsset],
    stage_dir: pathlib.Path,
    *,
    tag: str = DEFAULT_WEIGHTS_TAG,
    repo: str = DEFAULT_REPO,
    repo_root: pathlib.Path | None = None,
    preset_names: collections.abc.Sequence[str] | None = None,
) -> tuple[list[pathlib.Path], pathlib.Path]:
    """Stage flat-named checkpoints, preset JSONs, and ``weights-manifest.json``.

    Uses hardlinks when on the same filesystem (instant, zero extra disk space)
    and falls back to ``shutil.copy2`` across filesystems. When ``repo_root`` is
    supplied, also stages the active preset manifests as ``preset--<name>.json``
    and records their versions, SHA-256 digests, and ``required_capabilities``
    under ``presets`` in ``weights-manifest.json`` so installed Desktop and CLI
    clients can pull compatible preset updates automatically without breaking
    older binaries.

    Args:
        assets: Verified weight asset descriptors.
        stage_dir: Empty destination directory for upload staging.
        tag: GitHub Release tag name.
        repo: GitHub ``owner/repo`` slug.
        repo_root: Optional repository root for staging ``configs/generation/*.json``.
        preset_names: Optional subset of preset names (defaults to all presets).

    Returns:
        Tuple ``(staged_paths, manifest_path)`` including the JSON manifest.
    """
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_paths: list[pathlib.Path] = []
    manifest_entries: list[dict[str, object]] = []
    for asset in assets:
        dst = stage_dir / asset.asset_name
        try:
            dst.hardlink_to(asset.source_path)
        except OSError:
            shutil.copy2(asset.source_path, dst)
        staged_paths.append(dst)
        manifest_entries.append(
            {
                "rel_path": asset.rel_path,
                "asset_name": asset.asset_name,
                "sha256": asset.sha256,
                "size_bytes": asset.size_bytes,
                "presets": list(asset.presets),
            }
        )

    presets_meta: dict[str, dict[str, object]] = {}
    if repo_root is not None:
        presets_dir = presets.get_default_presets_dir(repo_root)
        raw_names = (
            [n.strip() for n in preset_names if n.strip()]
            if preset_names
            else presets.list_presets(presets_dir)
        )
        target_names = [
            presets.get_default_preset_name(presets_dir)
            if n == presets.DEFAULT_PRESET_ALIAS
            else n
            for n in raw_names
        ]
        for name in sorted(dict.fromkeys(target_names)):
            src_json = presets_dir / f"{name}.json"
            if not src_json.is_file():
                continue
            loaded = presets.load_preset(src_json)
            asset_name = preset_sync.preset_release_asset_name(name)
            dst_json = stage_dir / asset_name
            shutil.copy2(src_json, dst_json)
            staged_paths.append(dst_json)
            presets_meta[name] = {
                "version": loaded.version,
                "asset_name": asset_name,
                "sha256": preset_loading.compute_file_sha256(dst_json),
                "size_bytes": dst_json.stat().st_size,
                "required_capabilities": list(
                    presets.infer_preset_capabilities(loaded)
                ),
            }

    manifest_path = stage_dir / "weights-manifest.json"
    manifest_payload: dict[str, object] = {
        "schema_version": 1,
        "repo": repo,
        "tag": tag,
        "base_url": f"https://github.com/{repo}/releases/download/{tag}",
        "license": license_compliance.WEIGHTS_LICENSE_SUMMARY,
        "license_url": f"https://github.com/{repo}/blob/HEAD/LICENSE-WEIGHTS",
        "assets": manifest_entries,
    }
    if presets_meta:
        manifest_payload["presets"] = presets_meta
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )
    staged_paths.append(manifest_path)
    if repo_root is not None:
        weights_license = repo_root / "LICENSE-WEIGHTS"
        if weights_license.is_file():
            dst_license = stage_dir / "LICENSE-WEIGHTS"
            shutil.copy2(weights_license, dst_license)
            staged_paths.append(dst_license)
    return staged_paths, manifest_path


def _to_cli_path(path: pathlib.Path, *, gh_bin: str) -> str:
    if gh_bin.lower().endswith(".exe") and str(path).startswith("/"):
        proc = subprocess.run(
            ["wslpath", "-w", str(path)],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
        raise RuntimeError(
            f"wslpath -w failed for {path}: {proc.stderr.strip() or f'exit {proc.returncode}'}"
        )
    return str(path)


def publish_weights_release(
    *,
    repo_root: pathlib.Path,
    preset_names: collections.abc.Sequence[str] | None = None,
    repo: str = DEFAULT_REPO,
    tag: str = DEFAULT_WEIGHTS_TAG,
    gh_bin: str | None = None,
    dry_run: bool = False,
) -> list[StagedWeightAsset]:
    """Verify and upload preset checkpoints to GitHub Releases under ``tag``.

    Args:
        repo_root: StepCOVNet repository root directory.
        preset_names: Optional subset of preset names (defaults to all presets).
        repo: GitHub ``owner/repo`` slug.
        tag: GitHub Release tag hosting weight assets (default ``"weights"``).
        gh_bin: Optional explicit path to ``gh`` / ``gh.exe``.
        dry_run: Verify checkpoints and print upload plan without calling GitHub.

    Returns:
        List of verified :class:`StagedWeightAsset` items published (or planned).

    Raises:
        RuntimeError: If a GitHub CLI command fails.
    """
    assets = collect_verified_weight_assets(
        repo_root=repo_root, preset_names=preset_names
    )
    if dry_run:
        return assets

    if preset_names:
        presets_dir = presets.get_default_presets_dir(repo_root)
        all_names = set(presets.list_presets(presets_dir))
        req_names = {
            presets.get_default_preset_name(presets_dir)
            if n.strip() == presets.DEFAULT_PRESET_ALIAS
            else n.strip()
            for n in preset_names
            if n.strip()
        }
        if all_names and not all_names.issubset(req_names):
            missing = sorted(all_names - req_names)
            raise ValueError(
                "Refusing partial --preset live upload that would overwrite "
                f"weights-manifest.json and drop presets {missing}; omit "
                "--preset to publish all presets together (or use --dry-run)."
            )

    resolved_gh = resolve_gh_binary(gh_bin)
    # Stage under a Windows-accessible temp dir when using WSL -> gh.exe.
    tmp_parent: str | None = None
    if resolved_gh.lower().endswith(".exe"):
        win_tmp = pathlib.Path("/mnt/c/Users")
        if win_tmp.is_dir():
            cand = repo_root / "models" / f".publish_stage_{uuid.uuid4().hex[:8]}"
            cand.mkdir(parents=True, exist_ok=True)
            tmp_parent = str(cand)

    try:
        with tempfile.TemporaryDirectory(
            prefix="stepcovnet_weights_rel_", dir=tmp_parent
        ) as tmp:
            stage_dir = pathlib.Path(tmp)
            staged_paths, _manifest = stage_assets_for_upload(
                assets,
                stage_dir,
                tag=tag,
                repo=repo,
                repo_root=repo_root,
                preset_names=preset_names,
            )

            view_res = subprocess.run(
                [resolved_gh, "release", "view", tag, "--repo", repo],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            notes = (
                "SHA-256 verified generation preset checkpoints for StepCOVNet Desktop "
                "(Fast & Best presets). Downloaded automatically from the Models tab.\n\n"
                f"License: {license_compliance.WEIGHTS_LICENSE_SUMMARY}."
            )
            if view_res.returncode != 0:
                create_res = subprocess.run(
                    [
                        resolved_gh,
                        "release",
                        "create",
                        tag,
                        "--repo",
                        repo,
                        "--title",
                        "Model Weights",
                        "--notes",
                        notes,
                        "--latest=false",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60.0,
                    check=False,
                )
                if create_res.returncode != 0:
                    view_hint = (
                        f" (preceding view stderr: {view_res.stderr.strip()})"
                        if view_res.stderr.strip()
                        else ""
                    )
                    raise RuntimeError(
                        f"gh release create {tag!r} failed: "
                        f"{create_res.stderr.strip()}{view_hint}"
                    )
            else:
                edit_res = subprocess.run(
                    [
                        resolved_gh,
                        "release",
                        "edit",
                        tag,
                        "--repo",
                        repo,
                        "--notes",
                        notes,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60.0,
                    check=False,
                )
                if edit_res.returncode != 0:
                    raise RuntimeError(
                        f"gh release edit {tag!r} failed: {edit_res.stderr.strip()}"
                    )

            cli_files = [_to_cli_path(p, gh_bin=resolved_gh) for p in staged_paths]
            upload_res = subprocess.run(
                [
                    resolved_gh,
                    "release",
                    "upload",
                    tag,
                    *cli_files,
                    "--repo",
                    repo,
                    "--clobber",
                ],
                capture_output=True,
                text=True,
                timeout=_GH_TIMEOUT_SEC,
                check=False,
            )
            if upload_res.returncode != 0:
                raise RuntimeError(
                    f"gh release upload failed: {upload_res.stderr.strip()}"
                )
    finally:
        if tmp_parent:
            shutil.rmtree(tmp_parent, ignore_errors=True)
    return assets


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``tools.release.publish_weights_release``."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify and upload Fast & Best preset checkpoints to GitHub "
            "Releases so StepCOVNet Desktop can download them from the Models tab."
        )
    )
    parser.add_argument(
        "--preset",
        dest="presets",
        action="append",
        default=None,
        help="Preset name to publish (repeatable; defaults to all manifests).",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub owner/repo slug (default: {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--tag",
        default=DEFAULT_WEIGHTS_TAG,
        help=f"GitHub Release tag name (default: {DEFAULT_WEIGHTS_TAG}).",
    )
    parser.add_argument(
        "--gh-bin",
        default=None,
        help="Optional explicit path to gh / gh.exe binary.",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional repository root override.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify local checkpoints and print planned assets without uploading.",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for publishing generation preset weights to GitHub Releases."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = (
        pathlib.Path(args.repo_root).resolve()
        if args.repo_root
        else pathlib.Path(__file__).resolve().parents[2]
    )
    assets = publish_weights_release(
        repo_root=root,
        preset_names=args.presets,
        repo=str(args.repo),
        tag=str(args.tag),
        gh_bin=args.gh_bin,
        dry_run=bool(args.dry_run),
    )
    total_mib = sum(a.size_bytes for a in assets) / (1024 * 1024)
    verb = "Verified (dry-run)" if args.dry_run else "Published"
    print(
        f"[publish_weights_release] {verb} {len(assets)} checkpoints "
        f"({total_mib:.1f} MiB) -> {args.repo}@{args.tag}"
    )
    return 0


__all__ = [
    "DEFAULT_REPO",
    "DEFAULT_WEIGHTS_TAG",
    "StagedWeightAsset",
    "build_parser",
    "collect_verified_weight_assets",
    "main",
    "publish_weights_release",
    "resolve_gh_binary",
    "stage_assets_for_upload",
]


if __name__ == "__main__":
    raise SystemExit(main())
