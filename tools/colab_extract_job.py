"""Generic Colab feature-extraction + tar-archiving runner for colab_run_remote.sh."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for Colab feature-extraction jobs."""
    parser = argparse.ArgumentParser(
        description="Run feature extraction steps and pack Drive-ready tar archives."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model_output_dir", type=str, required=True)
    return parser


def pack_archive(
    data_root: pathlib.Path,
    dataset: str,
    pattern: str,
    out_tar: pathlib.Path,
) -> int:
    """Pack files matching ``pattern`` under ``data_root / dataset`` into a tar archive."""
    src_dir = data_root / dataset
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {src_dir}")
    matches = sorted(p for p in src_dir.rglob(pattern) if p.is_file())
    if not matches:
        raise RuntimeError(f"No files matching '{pattern}' under {src_dir}")
    t0 = time.time()
    with tarfile.open(out_tar, "w") as tf:
        for p in matches:
            arcname = p.relative_to(data_root).as_posix()
            tf.add(p, arcname=arcname)
    mb = out_tar.stat().st_size / (1024 * 1024)
    print(
        f"[extract-job] Packed {len(matches)} files -> {out_tar.name} "
        f"({mb:.1f} MiB in {time.time() - t0:.1f}s)",
        flush=True,
    )
    return len(matches)


def main(argv: list[str] | None = None) -> int:
    """Run configured extraction steps and write ``extract_summary.json``."""
    args = build_parser().parse_args(argv)
    spec = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.model_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(spec.get("data_root", "data"))

    env = os.environ.copy()
    env["PYTHONPATH"] = f"src:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PYTHONUNBUFFERED"] = "1"

    for raw_p in spec.get("cleanup_paths", []):
        cp = pathlib.Path(str(raw_p))
        if cp.exists():
            print(f"[extract-job] Cleaning up prior path: {cp}", flush=True)
            if cp.is_dir():
                shutil.rmtree(cp, ignore_errors=True)
            else:
                cp.unlink(missing_ok=True)

    pip_pkgs = [str(p) for p in spec.get("pip_install", []) if str(p).strip()]
    if pip_pkgs:
        print(f"[extract-job] Installing optional packages: {pip_pkgs}", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *pip_pkgs],
            check=True,
            env=env,
        )

    summary: list[dict[str, object]] = []
    for i, step in enumerate(spec.get("steps", []), start=1):
        name = str(step.get("name", f"step_{i}"))
        raw_cmd = [str(x) for x in step.get("cmd", [])]
        cmd = [sys.executable if x == "{PYTHON}" else x for x in raw_cmd]
        print(f"[extract-job] ({i}) Running {name}: {' '.join(cmd)}", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True, env=env)
        elapsed = time.time() - t0
        print(f"[extract-job] ({i}) Completed {name} in {elapsed:.1f}s", flush=True)

        packed = 0
        archive_name = str(step.get("archive_name", "")).strip()
        if archive_name:
            packed = pack_archive(
                data_root=data_root,
                dataset=str(step["tar_dataset"]),
                pattern=str(step["tar_glob"]),
                out_tar=out_dir / f"{archive_name}.tar",
            )
        summary.append(
            {
                "name": name,
                "elapsed_sec": round(elapsed, 2),
                "archive_name": archive_name,
                "files_packed": packed,
            }
        )

    (out_dir / "extract_summary.json").write_text(
        json.dumps({"steps": summary}, indent=2),
        encoding="utf-8",
    )
    print("[extract-job] All extraction steps complete.", flush=True)
    return 0


__all__ = ["build_parser", "main", "pack_archive"]
