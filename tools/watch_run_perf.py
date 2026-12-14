"""Background training-log watcher that exits non-zero on live perf/OOM anomalies.

Tails a long-running training task log (e.g. a background ``colab_run_remote.sh``
task log) and exits with code ``1`` as soon as any new ``[PERF WARNING]``,
``HIGH_DATA_STALL`` (>15%), ``LOW_GPU_UTIL`` (<75%), ``OOM_OR_SIGKILL``,
``VRAM_OR_RAM_CLIFF``, or ``RECOMPILE_OR_EAGER`` appears in newly appended bytes.
Exits with code ``0`` when the run completes cleanly or ``--max-seconds`` elapses.
"""

from __future__ import annotations

import argparse
import pathlib
import time

from tools import rsi_hook

_COMPLETION_MARKERS = (
    "Remote training completed with exit code 0.",
    "Saved locally:",
)


def scan_chunk(chunk: str) -> tuple[list[str], list[str], bool]:
    """Scan a newly appended log chunk for anomalies and completion markers.

    Returns:
        Tuple ``(hits, matching_lines, is_complete)``.
    """
    hits = rsi_hook.detect_anomalies_in_text(chunk)
    matching_lines: list[str] = []
    if hits:
        for line in chunk.splitlines():
            if rsi_hook.detect_anomalies_in_text(line):
                matching_lines.append(line.strip())
    is_complete = any(marker in chunk for marker in _COMPLETION_MARKERS)
    return hits, matching_lines, is_complete


def watch_log(
    log_path: pathlib.Path,
    *,
    interval_s: float = 15.0,
    max_seconds: float = 7200.0,
    from_start: bool = False,
) -> int:
    """Tail ``log_path`` until a live anomaly (exit 1) or clean finish (exit 0)."""
    deadline = time.monotonic() + max(0.1, float(max_seconds))
    offset = 0
    if not from_start and log_path.is_file():
        try:
            offset = log_path.stat().st_size
        except OSError:
            offset = 0

    while True:
        if log_path.is_file():
            try:
                size = log_path.stat().st_size
                if size < offset:
                    offset = 0
                if size > offset:
                    with log_path.open("rb") as fh:
                        fh.seek(offset)
                        raw = fh.read(size - offset)
                    offset = size
                    chunk = raw.decode("utf-8", errors="replace")
                    hits, lines, is_complete = scan_chunk(chunk)
                    if hits:
                        print(
                            f"[watch-run-perf] ANOMALY ({', '.join(hits)}) in {log_path}:",
                            flush=True,
                        )
                        for line in lines[:10]:
                            print(f"  {line}", flush=True)
                        return 1
                    if is_complete:
                        print(
                            f"[watch-run-perf] Clean completion detected in {log_path}.",
                            flush=True,
                        )
                        return 0
            except OSError:
                pass
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return 0
        time.sleep(min(max(0.05, float(interval_s)), remaining))


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Watch a training log and exit 1 immediately on new perf/OOM anomalies."
    )
    parser.add_argument("log_path", type=pathlib.Path, help="Log file to tail")
    parser.add_argument(
        "--interval", type=float, default=15.0, help="Poll interval seconds"
    )
    parser.add_argument(
        "--max-seconds", type=float, default=7200.0, help="Max watch duration seconds"
    )
    parser.add_argument(
        "--from-start",
        action="store_true",
        help="Scan existing file contents from byte 0 instead of current EOF",
    )
    args = parser.parse_args(argv)
    return watch_log(
        args.log_path,
        interval_s=args.interval,
        max_seconds=args.max_seconds,
        from_start=args.from_start,
    )


if __name__ == "__main__":
    raise SystemExit(main())
