"""Extract resumable float16 ``*.chroma.npy`` sidecars for Stage-2B chroma_contour_sim.

Uses the exact shared ``stepcovnet.musicality.audio.extract_audio_features_for_musicality``
extractor (12-bin ``chroma_stft``, ``sr=22050``, ``hop_length=220``) so training
and live generation stay bit-exact while keeping Colab ``<dataset>__chroma``
archives compact (~50-150 MB across ~1,859 songs).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import sys
import tempfile
import time
from collections.abc import Sequence

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from stepcovnet.musicality import audio as musicality_audio
from stepcovnet.stage2 import motif_local_sim

_AUDIO_EXTS: frozenset[str] = frozenset(
    {".ogg", ".mp3", ".wav", ".flac", ".m4a", ".aac"}
)
_DEFAULT_INDEXES: tuple[str, ...] = (
    "data/final_data/training_index.json",
    "data/literature_fraxtil_orig/training_index_standard.json",
    "data/pad_expansion/training_index_clean.json",
    "data/multigenre/training_index_clean.json",
)


def _discover_audio_from_index(index_path: pathlib.Path) -> list[pathlib.Path]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    base = index_path.parent
    seen: set[pathlib.Path] = set()
    out: list[pathlib.Path] = []
    for entry in data.get("entries", []):
        rel = entry.get("audio_relpath") or ""
        if not rel:
            continue
        ap = (base / rel).resolve()
        if ap not in seen:
            seen.add(ap)
            out.append(ap)
    return out


def _discover_audio_from_dir(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(
        p.resolve()
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in _AUDIO_EXTS
    )


def _extract_one(
    audio_path: pathlib.Path,
    *,
    sr: int,
    hop_length: int,
    overwrite: bool,
    cache_dir: pathlib.Path | None,
) -> tuple[str, str]:
    out_path = audio_path.with_suffix(".chroma.npy")
    if out_path.is_file() and not overwrite:
        return ("skip", str(audio_path))
    if not audio_path.is_file():
        return ("missing", str(audio_path))
    feats = musicality_audio.extract_audio_features_for_musicality(
        audio_path,
        sr=sr,
        hop_length=hop_length,
        cache_dir=cache_dir,
    )
    if feats is None or feats.chroma.ndim != 2 or int(feats.chroma.shape[0]) != 12:
        return ("failed", str(audio_path))
    arr_f16 = np.asarray(feats.chroma, dtype=np.float16)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.stem}.",
        suffix=".tmp.npy",
    )
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, arr_f16, allow_pickle=False)
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return ("ok", str(audio_path))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract float16 *.chroma.npy sidecars for Stage-2B training/Colab."
    )
    parser.add_argument(
        "--index",
        action="append",
        default=[],
        help="Training index JSON path (repeatable; defaults to all 4 Stage-2 corpora).",
    )
    parser.add_argument(
        "--dir",
        action="append",
        default=[],
        help="Directory to scan recursively for audio files (repeatable).",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=motif_local_sim.DEFAULT_CHROMA_SR,
        help="Audio sample rate in Hz (default: 22050).",
    )
    parser.add_argument(
        "--hop-length",
        type=int,
        default=motif_local_sim.DEFAULT_CHROMA_HOP_LENGTH,
        help="STFT hop length in samples (default: 220).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, os.cpu_count() or 1)),
        help="Number of parallel CPU worker processes.",
    )
    parser.add_argument(
        "--cache-dir",
        default="",
        help="Optional musicality_audio disk cache dir to reuse.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract even if *.chroma.npy already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of audio files to process (0 = all).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    seen: set[pathlib.Path] = set()
    targets: list[pathlib.Path] = []

    def _add(paths: Sequence[pathlib.Path]) -> None:
        for p in paths:
            if p not in seen:
                seen.add(p)
                targets.append(p)

    if args.index or args.dir:
        for idx_s in args.index:
            _add(_discover_audio_from_index(pathlib.Path(idx_s)))
        for dir_s in args.dir:
            _add(_discover_audio_from_dir(pathlib.Path(dir_s)))
    else:
        for idx_s in _DEFAULT_INDEXES:
            idx_p = pathlib.Path(idx_s)
            if idx_p.is_file():
                _add(_discover_audio_from_index(idx_p))

    if args.limit > 0:
        targets = targets[: int(args.limit)]
    if not targets:
        print("[extract_chroma] No audio files discovered.", flush=True)
        return 1

    cache_dir = pathlib.Path(args.cache_dir) if args.cache_dir.strip() else None
    t0 = time.monotonic()
    counts = {"ok": 0, "skip": 0, "missing": 0, "failed": 0}
    sample_bad: list[str] = []

    def _record(status: str, path_s: str) -> None:
        counts[status] += 1
        if status in ("missing", "failed") and len(sample_bad) < 5:
            sample_bad.append(f"{status}:{path_s}")

    eff_workers = max(1, min(int(args.workers), len(targets)))
    if eff_workers == 1:
        for ap in targets:
            st, ps = _extract_one(
                ap,
                sr=int(args.sr),
                hop_length=int(args.hop_length),
                overwrite=bool(args.overwrite),
                cache_dir=cache_dir,
            )
            _record(st, ps)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=eff_workers) as pool:
            futs = [
                pool.submit(
                    _extract_one,
                    ap,
                    sr=int(args.sr),
                    hop_length=int(args.hop_length),
                    overwrite=bool(args.overwrite),
                    cache_dir=cache_dir,
                )
                for ap in targets
            ]
            for fut in concurrent.futures.as_completed(futs):
                st, ps = fut.result()
                _record(st, ps)

    elapsed = time.monotonic() - t0
    print(
        f"[extract_chroma] total={len(targets)} ok={counts['ok']} skip={counts['skip']} "
        f"missing={counts['missing']} failed={counts['failed']} elapsed={elapsed:.1f}s"
        + (f" sample_bad={sample_bad}" if sample_bad else ""),
        flush=True,
    )
    return 0 if (counts["missing"] == 0 and counts["failed"] == 0) else 2


if __name__ == "__main__":
    raise SystemExit(main())
