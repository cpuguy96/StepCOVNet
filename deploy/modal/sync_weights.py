"""Verify SHA-256 digests and sync ``configs/generation/fast.json`` checkpoints to Modal Volume."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FAST_PRESET_PATH = REPO_ROOT / "configs" / "generation" / "fast.json"
DEFAULT_VOLUME_NAME = "stepcovnet-fast-weights"


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_fast_checkpoint_entries(
    preset_path: pathlib.Path = FAST_PRESET_PATH,
) -> list[tuple[pathlib.Path, str, str]]:
    """Return ``(local_path, rel_posix_path, expected_sha256)`` for every model in ``fast.json``."""
    data = json.loads(preset_path.read_text(encoding="utf-8"))
    entries: list[tuple[pathlib.Path, str, str]] = []

    for section in ("stage1", "stage2"):
        for model_spec in data.get(section, {}).get("models", []):
            rel = str(model_spec["path"])
            sha = str(model_spec.get("sha256", ""))
            entries.append((REPO_ROOT / rel, rel, sha))
            if section == "stage1":
                run_name = pathlib.Path(rel).parent.name
                cfg_local = REPO_ROOT / "configs" / "stage1" / f"{run_name}.json"
                if cfg_local.is_file():
                    cfg_rel = f"configs/stage1/{run_name}.json"
                    entries.append((cfg_local, cfg_rel, ""))

    s2 = data.get("stage2", {})
    kp_rel = s2.get("decoding", {}).get("selection_kind_planner_path")
    kp_sha = str(s2.get("kind_planner_sha256", ""))
    if kp_rel:
        entries.append((REPO_ROOT / str(kp_rel), str(kp_rel), kp_sha))

    return entries


def verify_local_checkpoints(
    entries: list[tuple[pathlib.Path, str, str]],
) -> None:
    """Confirm all checkpoint files exist locally and match SHA-256 digests."""
    for local_path, rel, expected_sha in entries:
        if not local_path.is_file():
            raise FileNotFoundError(f"Missing local checkpoint: {local_path}")
        if expected_sha:
            actual = _sha256_file(local_path)
            if actual != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual}"
                )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to verify and upload ``fast`` checkpoints to Modal Volume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--volume",
        default=DEFAULT_VOLUME_NAME,
        help="Target Modal Volume name.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify local files & hashes without calling `modal volume put`.",
    )
    args = parser.parse_args(argv)

    entries = collect_fast_checkpoint_entries()
    verify_local_checkpoints(entries)
    total_mb = sum(p.stat().st_size for p, _, _ in entries) / (1024 * 1024)
    print(f"Verified {len(entries)} fast-preset checkpoints ({total_mb:.1f} MB total).")

    if args.dry_run:
        for _, rel, _ in entries:
            print(f"  [dry-run] modal volume put {args.volume} {rel} /{rel}")
        return 0

    for local_path, rel, _ in entries:
        cmd = [
            "modal",
            "volume",
            "put",
            "--force",
            args.volume,
            str(local_path),
            f"/{rel}",
        ]
        print(f"Uploading {rel} -> modal://{args.volume}/{rel}")
        subprocess.run(cmd, check=True)
    print("All fast-preset checkpoints synced to Modal Volume.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
