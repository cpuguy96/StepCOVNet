"""Sync generation preset ``.pt`` checkpoints with a private rclone remote.

Reads repo-relative checkpoint paths and pinned SHA-256 digests from
``configs/generation/*.json`` so moving to a new machine is a one-command
``python scripts/sync_generation_models.py --pull`` with automatic checksum
verification.
"""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import Any

DEFAULT_REMOTE = "gdrive:StepCOVNet/release_models"
REMOTE_ENV_VAR = "STEPCOVNET_MODEL_REMOTE"
_SHA256_CHUNK_BYTES = 1024 * 1024


@dataclasses.dataclass(frozen=True)
class CheckpointEntry:
    """Unique checkpoint referenced by one or more generation preset manifests."""

    rel_path: str
    sha256: str
    presets: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class VerifyResult:
    """Local verification status for a single :class:`CheckpointEntry`."""

    entry: CheckpointEntry
    status: str
    size_bytes: int
    actual_sha256: str = ""


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def _normalize_repo_rel_path(raw_path: str) -> str:
    """Validate and normalize a manifest checkpoint path to repo-relative POSIX."""
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("Checkpoint path inside preset manifest is empty.")
    pure = pathlib.PurePosixPath(cleaned)
    if pure.is_absolute() or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise ValueError(
            f"Preset checkpoint path must be repo-relative, got absolute path {raw_path!r}."
        )
    if ".." in pure.parts:
        raise ValueError(
            f"Preset checkpoint path must not escape repo root: {raw_path!r}."
        )
    return pure.as_posix()


def _default_presets_dir(repo_root: pathlib.Path) -> pathlib.Path:
    return repo_root / "configs" / "generation"


def _load_preset_manifest_json(
    name: str, *, presets_dir: pathlib.Path
) -> dict[str, Any]:
    """Load a generation preset JSON manifest using pure stdlib (zero torch).

    Args:
        name: Preset name or ``"default"`` pointer.
        presets_dir: Directory containing ``*.json`` preset manifests.

    Returns:
        Parsed JSON object mapping for the resolved preset manifest.

    Raises:
        FileNotFoundError: If the pointer or target preset manifest is missing.
        ValueError: If the manifest file does not contain a JSON object.
    """
    key = name.strip()
    if key == "default":
        default_path = presets_dir / "default.json"
        if not default_path.is_file():
            raise FileNotFoundError(f"Default preset pointer not found: {default_path}")
        pointer = json.loads(default_path.read_text(encoding="utf-8"))
        key = str(pointer.get("preset") or pointer.get("default") or "").strip()
    manifest_path = presets_dir / f"{key}.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Preset manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Preset manifest must be a JSON object: {manifest_path}")
    return data


def collect_preset_checkpoints(
    preset_names: collections.abc.Sequence[str] | None = None,
    *,
    presets_dir: pathlib.Path | None = None,
) -> list[CheckpointEntry]:
    """Collect deduplicated checkpoint entries referenced by generation presets.

    Args:
        preset_names: Preset names to include (e.g. ``["champion"]`` or
            ``["all"]``). Defaults to all non-pointer manifests in
            ``presets_dir``.
        presets_dir: Optional override for ``configs/generation``.

    Returns:
        Sorted list of unique :class:`CheckpointEntry` objects.

    Raises:
        ValueError: If two presets reference the same path with conflicting
            pinned SHA-256 hashes, or if a path escapes the repository root.
    """
    resolved_dir = (
        presets_dir if presets_dir is not None else _default_presets_dir(_repo_root())
    )
    requested = list(preset_names) if preset_names else ["all"]
    if any(name.strip().lower() == "all" for name in requested):
        names_to_load = [
            p.stem
            for p in sorted(resolved_dir.glob("*.json"))
            if p.name != "default.json"
        ]
    else:
        names_to_load = [name.strip() for name in requested if name.strip()]

    by_path: dict[str, tuple[str, list[str]]] = {}

    def _record(raw_path: str, sha: str, preset_label: str) -> None:
        rel = _normalize_repo_rel_path(raw_path)
        norm_sha = sha.strip().lower()
        existing = by_path.get(rel)
        if existing is None:
            by_path[rel] = (norm_sha, [preset_label])
            return
        prev_sha, owners = existing
        if prev_sha and norm_sha and prev_sha != norm_sha:
            raise ValueError(
                f"Conflicting sha256 for {rel}: {prev_sha} vs {norm_sha} "
                f"(presets {owners} vs {preset_label})"
            )
        merged_sha = prev_sha or norm_sha
        if preset_label not in owners:
            owners.append(preset_label)
        by_path[rel] = (merged_sha, owners)

    for name in names_to_load:
        manifest = _load_preset_manifest_json(name, presets_dir=resolved_dir)
        label = str(manifest.get("name") or name).strip()
        stage1 = manifest.get("stage1") or {}
        stage2 = manifest.get("stage2") or {}
        for spec in (*stage1.get("models", ()), *stage2.get("models", ())):
            _record(str(spec.get("path", "")), str(spec.get("sha256", "")), label)
        s1_comb_path = stage1.get("combiner_path")
        if s1_comb_path:
            _record(
                str(s1_comb_path),
                str(stage1.get("combiner_sha256") or ""),
                label,
            )
        meta_path = stage2.get("meta_stacker_path")
        if meta_path:
            _record(
                str(meta_path),
                str(stage2.get("meta_stacker_sha256") or ""),
                label,
            )
        decoding = stage2.get("decoding") or {}
        kp_multi = decoding.get("selection_kind_planner_paths")
        if kp_multi:
            raw_kp_shas = stage2.get("kind_planner_sha256s")
            kp_shas = raw_kp_shas if isinstance(raw_kp_shas, list) else []
            for idx, kp_item in enumerate(kp_multi):
                _record(
                    str(kp_item),
                    str(kp_shas[idx] or "") if idx < len(kp_shas) else "",
                    label,
                )
        elif kp_path := decoding.get("selection_kind_planner_path"):
            _record(
                str(kp_path),
                str(stage2.get("kind_planner_sha256") or ""),
                label,
            )
        lv_path = decoding.get("selection_learned_verifier_path")
        if lv_path:
            _record(
                str(lv_path),
                str(stage2.get("learned_verifier_sha256") or ""),
                label,
            )

    return [
        CheckpointEntry(
            rel_path=rel,
            sha256=sha,
            presets=tuple(sorted(owners)),
        )
        for rel, (sha, owners) in sorted(by_path.items())
    ]


def compute_file_sha256(path: pathlib.Path) -> str:
    """Compute lowercase hex SHA-256 digest of ``path`` in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_SHA256_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_local_checkpoints(
    entries: collections.abc.Sequence[CheckpointEntry],
    *,
    repo_root: pathlib.Path,
    check_sha256: bool = True,
) -> list[VerifyResult]:
    """Verify presence and optional SHA-256 integrity of local checkpoints.

    Args:
        entries: Checkpoint entries to inspect.
        repo_root: Repository root directory.
        check_sha256: When ``True``, compute and compare SHA-256 for entries
            with a pinned digest.

    Returns:
        List of :class:`VerifyResult` matching ``entries`` order.
    """
    results: list[VerifyResult] = []
    for entry in entries:
        full_path = repo_root / entry.rel_path
        if not full_path.is_file():
            results.append(VerifyResult(entry=entry, status="MISSING", size_bytes=0))
            continue
        size_bytes = full_path.stat().st_size
        if check_sha256 and entry.sha256:
            actual = compute_file_sha256(full_path)
            status = "OK" if actual == entry.sha256 else "SHA_MISMATCH"
            results.append(
                VerifyResult(
                    entry=entry,
                    status=status,
                    size_bytes=size_bytes,
                    actual_sha256=actual,
                )
            )
        else:
            results.append(
                VerifyResult(entry=entry, status="OK", size_bytes=size_bytes)
            )
    return results


def resolve_rclone_binary(explicit: str | None = None) -> str:
    """Locate an executable ``rclone`` binary on PATH or ``~/.local/bin``.

    Args:
        explicit: Optional user-supplied path to ``rclone``.

    Returns:
        Executable path string.

    Raises:
        FileNotFoundError: If ``rclone`` cannot be found.
    """
    if explicit:
        found_explicit = shutil.which(explicit)
        if found_explicit:
            return found_explicit
        explicit_path = pathlib.Path(explicit)
        if explicit_path.is_file():
            return str(explicit_path)
        raise FileNotFoundError(f"rclone binary not found: {explicit}")

    for name in ("rclone", "rclone.exe"):
        found = shutil.which(name)
        if found:
            return found
    local_cand = pathlib.Path.home() / ".local" / "bin" / "rclone"
    if local_cand.is_file():
        return str(local_cand)
    raise FileNotFoundError(
        "rclone binary not found on PATH or ~/.local/bin/rclone. "
        "Run `bash scripts/colab_cloud_bootstrap.sh` or install rclone first."
    )


def run_rclone_transfer(
    *,
    direction: str,
    entries: collections.abc.Sequence[CheckpointEntry],
    repo_root: pathlib.Path,
    remote: str,
    rclone_bin: str,
    transfers: int = 6,
    dry_run: bool = False,
) -> int:
    """Run ``rclone copy --files-from-raw`` to push or pull preset checkpoints.

    Args:
        direction: Either ``"push"`` (local -> remote) or ``"pull"``
            (remote -> local).
        entries: Checkpoint entries to sync.
        repo_root: Local repository root.
        remote: Destination/source rclone remote path (e.g.
            ``gdrive:StepCOVNet/release_models``).
        rclone_bin: Resolved path to ``rclone`` executable.
        transfers: Parallel file transfer concurrency.
        dry_run: Pass ``--dry-run`` to ``rclone`` without copying bytes.

    Returns:
        Subprocess exit code from ``rclone``.

    Raises:
        ValueError: If ``direction`` is not ``"push"`` or ``"pull"``.
    """
    if direction not in ("push", "pull"):
        raise ValueError(f"Unsupported transfer direction: {direction!r}")
    if not entries:
        return 0
    src = str(repo_root) if direction == "push" else remote
    dst = remote if direction == "push" else str(repo_root)

    if direction == "push" and not dry_run:
        mk_res = subprocess.run([rclone_bin, "mkdir", remote], check=False)
        if mk_res.returncode != 0:
            return int(mk_res.returncode)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".txt",
        prefix="stepcovnet_rclone_files_",
        delete=False,
    ) as tmp_file:
        tmp_path = pathlib.Path(tmp_file.name)
        tmp_file.write("\n".join(entry.rel_path for entry in entries) + "\n")

    try:
        cmd = [
            rclone_bin,
            "copy",
            src,
            dst,
            "--files-from-raw",
            str(tmp_path),
            "--transfers",
            str(max(1, int(transfers))),
            "--checkers",
            "8",
            "--no-traverse",
            "--stats-one-line",
            "--stats",
            "10s",
        ]
        if dry_run:
            cmd.append("--dry-run")
        completed = subprocess.run(cmd, check=False)
        return int(completed.returncode)
    finally:
        tmp_path.unlink(missing_ok=True)


def _print_verify_report(results: collections.abc.Sequence[VerifyResult]) -> bool:
    total_bytes = sum(item.size_bytes for item in results)
    ok_count = sum(1 for item in results if item.status == "OK")
    print(
        f"[sync_generation_models] Verified {ok_count}/{len(results)} checkpoints "
        f"({total_bytes / (1024**3):.2f} GiB local):"
    )
    for item in results:
        size_mib = item.size_bytes / (1024**2)
        presets_str = ",".join(item.entry.presets)
        suffix = ""
        if item.status == "SHA_MISMATCH":
            suffix = (
                f" (expected {item.entry.sha256[:12]}..., "
                f"got {item.actual_sha256[:12]}...)"
            )
        print(
            f"  [{item.status:12s}] {size_mib:6.1f} MiB  [{presets_str}]  "
            f"{item.entry.rel_path}{suffix}"
        )
    return ok_count == len(results)


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for verifying, pushing, or pulling preset checkpoints."""
    parser = argparse.ArgumentParser(
        description=(
            "Sync generation preset .pt checkpoints (configs/generation/*.json) "
            "to/from a private rclone remote with SHA-256 verification."
        )
    )
    action_group = parser.add_mutually_exclusive_group()
    action_group.add_argument(
        "--verify",
        action="store_true",
        help="Verify local preset checkpoints exist and match pinned sha256 (default).",
    )
    action_group.add_argument(
        "--push",
        action="store_true",
        help="Verify local preset checkpoints and upload them to the remote.",
    )
    action_group.add_argument(
        "--pull",
        action="store_true",
        help="Download preset checkpoints from the remote and verify sha256.",
    )
    parser.add_argument(
        "--preset",
        dest="presets",
        action="append",
        default=None,
        help=(
            "Preset name to sync (repeatable; e.g. champion, fast, default, or all). "
            "Defaults to all manifests in configs/generation/."
        ),
    )
    parser.add_argument(
        "--remote",
        default=os.environ.get(REMOTE_ENV_VAR, "").strip() or DEFAULT_REMOTE,
        help=(
            f"rclone remote directory (default: ${REMOTE_ENV_VAR} or {DEFAULT_REMOTE})."
        ),
    )
    parser.add_argument(
        "--rclone-bin",
        default=None,
        help="Explicit path to rclone executable (auto-detected if omitted).",
    )
    parser.add_argument(
        "--transfers",
        type=int,
        default=6,
        help="Parallel rclone file transfers (default: 6).",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Check file presence only without computing SHA-256 digests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pass --dry-run to rclone without transferring any files.",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional override for local repository root.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    repo_root = (
        pathlib.Path(args.repo_root).resolve() if args.repo_root else _repo_root()
    )
    presets_dir = _default_presets_dir(repo_root)
    entries = collect_preset_checkpoints(args.presets, presets_dir=presets_dir)
    if not entries:
        print("[sync_generation_models] No checkpoints referenced by selected presets.")
        return 0

    check_sha = not bool(args.skip_sha256)
    if not args.push and not args.pull:
        results = verify_local_checkpoints(
            entries, repo_root=repo_root, check_sha256=check_sha
        )
        return 0 if _print_verify_report(results) else 1

    rclone_bin = resolve_rclone_binary(args.rclone_bin)
    if args.push:
        results = verify_local_checkpoints(
            entries, repo_root=repo_root, check_sha256=check_sha
        )
        if not _print_verify_report(results):
            print(
                "[sync_generation_models] Aborting --push: fix missing or "
                "mismatched local checkpoints first.",
                file=sys.stderr,
            )
            return 1
        print(
            f"[sync_generation_models] Pushing {len(entries)} checkpoints to "
            f"{args.remote}..."
        )
        rc = run_rclone_transfer(
            direction="push",
            entries=entries,
            repo_root=repo_root,
            remote=args.remote,
            rclone_bin=rclone_bin,
            transfers=args.transfers,
            dry_run=bool(args.dry_run),
        )
        if rc == 0:
            print(f"[sync_generation_models] Push complete -> {args.remote}")
        return rc

    print(
        f"[sync_generation_models] Pulling {len(entries)} checkpoints from "
        f"{args.remote} -> {repo_root}..."
    )
    rc = run_rclone_transfer(
        direction="pull",
        entries=entries,
        repo_root=repo_root,
        remote=args.remote,
        rclone_bin=rclone_bin,
        transfers=args.transfers,
        dry_run=bool(args.dry_run),
    )
    if rc != 0 or args.dry_run:
        return rc
    results = verify_local_checkpoints(
        entries, repo_root=repo_root, check_sha256=check_sha
    )
    return 0 if _print_verify_report(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
