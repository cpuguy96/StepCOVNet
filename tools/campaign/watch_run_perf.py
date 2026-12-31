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

from tools.agent import rsi_hook
from tools.ci import audit_train_log_perf

_COMPLETION_MARKERS = (
    "Remote training completed with exit code 0.",
    "Saved locally:",
)
_VAL_LINE_HINTS = ("ema_val_loss=", "val_loss=", "val_nll=", "OOF NLL=")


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
    is_complete = (not hits) and any(marker in chunk for marker in _COMPLETION_MARKERS)
    return hits, matching_lines, is_complete


def watch_log(
    log_path: pathlib.Path,
    *,
    interval_s: float = 15.0,
    max_seconds: float = 7200.0,
    stall_seconds: float = 600.0,
    from_start: bool = False,
) -> int:
    """Tail ``log_path`` until a live anomaly/stall (exit 1) or clean finish (exit 0)."""
    now0 = time.monotonic()
    deadline = now0 + max(0.1, float(max_seconds))
    last_activity = now0
    offset = 0
    completed_history = ""
    pending_line = ""
    if not from_start and log_path.is_file():
        try:
            raw0 = log_path.read_bytes()
            offset = len(raw0)
            text0 = raw0.decode("utf-8", errors="replace")
            nl0 = text0.rfind("\n")
            if nl0 >= 0:
                completed_history = text0[: nl0 + 1]
                pending_line = text0[nl0 + 1 :]
            else:
                pending_line = text0
        except OSError:
            offset = 0
            completed_history = ""
            pending_line = ""

    while True:
        grew = False
        if log_path.is_file():
            try:
                size = log_path.stat().st_size
                if size < offset:
                    offset = 0
                    completed_history = ""
                    pending_line = ""
                if size > offset:
                    grew = True
                    last_activity = time.monotonic()
                    with log_path.open("rb") as fh:
                        fh.seek(offset)
                        raw = fh.read(size - offset)
                    offset = size
                    chunk = raw.decode("utf-8", errors="replace")
                    combined = pending_line + chunk
                    nl = combined.rfind("\n")
                    if nl >= 0:
                        new_completed = combined[: nl + 1]
                        pending_line = combined[nl + 1 :]
                        completed_history += new_completed
                    else:
                        new_completed = ""
                        pending_line = combined
                    has_completion_in_pending = any(
                        marker in pending_line for marker in _COMPLETION_MARKERS
                    )
                    scan_text = combined if has_completion_in_pending else new_completed
                    hits, lines, is_complete = scan_chunk(scan_text)
                    if hits:
                        total_lines = len(lines)
                        shown = lines[:10]
                        truncated = total_lines - len(shown)
                        print(
                            f"[watch-run-perf] ANOMALY ({', '.join(hits)}) in {log_path}:",
                            flush=True,
                        )
                        if total_lines > 1:
                            for idx, line in enumerate(shown, start=1):
                                print(f"  [{idx}/{total_lines}] {line}", flush=True)
                            if truncated > 0:
                                print(
                                    f"  ... (+{truncated} more anomaly line(s) "
                                    f"truncated; inspect {log_path})",
                                    flush=True,
                                )
                            print(
                                f"[watch-run-perf] Address ALL {total_lines} anomaly "
                                "line(s) above (do not fix only the first and ignore "
                                "the rest) and re-attach watch_run_perf.py so "
                                "remaining epochs stay monitored.",
                                flush=True,
                            )
                        else:
                            for line in shown:
                                print(f"  {line}", flush=True)
                            print(
                                "[watch-run-perf] Re-attach watch_run_perf.py after "
                                "diagnosing/fixing so remaining epochs stay monitored.",
                                flush=True,
                            )
                        return 1
                    if is_complete:
                        ot = audit_train_log_perf.detect_overtrain_in_text(
                            completed_history + pending_line,
                            include_post_run=True,
                        )
                    elif new_completed and any(
                        h in new_completed for h in _VAL_LINE_HINTS
                    ):
                        ot = audit_train_log_perf.detect_overtrain_in_text(
                            completed_history,
                            include_post_run=None,
                        )
                    else:
                        ot = {"detected": False}
                    if ot["detected"]:
                        print(
                            f"[watch-run-perf] ANOMALY (OVERTRAIN_WARN) in {log_path}:",
                            flush=True,
                        )
                        print(f"  {ot['message']}", flush=True)
                        print(
                            "[watch-run-perf] Abort or early-stop to avoid wasting "
                            "compute on an overtraining tail.",
                            flush=True,
                        )
                        return 1
                    if is_complete:
                        print(
                            f"[watch-run-perf] Clean completion detected in {log_path}.",
                            flush=True,
                        )
                        return 0
            except OSError:
                pass
        now = time.monotonic()
        if not grew and float(stall_seconds) > 0.0:
            silent_s = now - last_activity
            if silent_s >= float(stall_seconds):
                print(
                    f"[watch-run-perf] ANOMALY (LOG_STALL) in {log_path}: "
                    f"no new log bytes for {silent_s:.0f}s (threshold={stall_seconds:.0f}s).",
                    flush=True,
                )
                print(
                    "[watch-run-perf] Re-attach watch_run_perf.py after "
                    "checking live remote state.",
                    flush=True,
                )
                return 1
        remaining = deadline - now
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
        "--stall-seconds",
        type=float,
        default=600.0,
        help="Exit 1 with LOG_STALL if no new log bytes arrive for this many seconds (0 disables)",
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
        stall_seconds=args.stall_seconds,
        from_start=args.from_start,
    )


if __name__ == "__main__":
    raise SystemExit(main())
