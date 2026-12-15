from __future__ import annotations

import pathlib
import threading
import time

from tools import watch_run_perf


def test_watch_run_perf_exits_one_immediately_on_new_data_stall(
    tmp_path: pathlib.Path,
) -> None:
    log_file = tmp_path / "task.log"
    log_file.write_text("[ep 001/010] (100.0s data=2.0s gpu=95.0s val=3.0s)\n")

    def _append_anomaly() -> None:
        time.sleep(0.15)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(
                "[ep 002/010] loss=0.9 val_loss=0.1 lr=1e-4 "
                "(240.0s data=65.0s gpu=165.0s val=10.0s)\n"
            )

    t = threading.Thread(target=_append_anomaly, daemon=True)
    t.start()
    rc = watch_run_perf.watch_log(log_file, interval_s=0.05, max_seconds=3.0)
    t.join(timeout=2.0)
    assert rc == 1


def test_watch_run_perf_exits_zero_on_clean_completion(
    tmp_path: pathlib.Path,
) -> None:
    log_file = tmp_path / "clean.log"
    log_file.write_text(
        "[ep 002/002] (110.0s data=2.0s gpu=100.0s val=8.0s)\n"
        "[colab-remote] Remote training completed with exit code 0.\n",
        encoding="utf-8",
    )
    rc = watch_run_perf.watch_log(
        log_file, interval_s=0.05, max_seconds=1.0, from_start=True
    )
    assert rc == 0


def test_watch_run_perf_exits_one_on_log_stall(tmp_path: pathlib.Path, capsys) -> None:
    log_file = tmp_path / "stalled.log"
    log_file.write_text("[ep 001/010] (100.0s data=2.0s gpu=95.0s val=3.0s)\n")
    rc = watch_run_perf.watch_log(
        log_file, interval_s=0.05, max_seconds=2.0, stall_seconds=0.15
    )
    assert rc == 1
    out = capsys.readouterr().out
    assert "LOG_STALL" in out
    assert "Re-attach watch_run_perf.py" in out


def test_watch_run_perf_ignore_tags_suppresses_triaged_perf_but_keeps_fatal(
    tmp_path: pathlib.Path,
) -> None:
    log_file = tmp_path / "triaged.log"
    log_file.write_text(
        "[ep 019/030] (166.0s data=55.0s gpu=105.0s val=6.0s)\n"
        "[PERF WARNING] epoch 19: CPU data stall 55.0s/160.0s (34.4% > 15%)\n"
        "[colab-remote] Remote training completed with exit code 0.\n",
        encoding="utf-8",
    )
    rc = watch_run_perf.main(
        [
            str(log_file),
            "--interval",
            "0.05",
            "--max-seconds",
            "1.0",
            "--from-start",
            "--ignore-tags",
            "PERF_WARNING,HIGH_DATA_STALL",
        ]
    )
    assert rc == 0

    fatal_log = tmp_path / "fatal.log"
    fatal_log.write_text(
        "[PERF WARNING] epoch 19: CPU data stall\n"
        "torch.OutOfMemoryError: CUDA out of memory.\n",
        encoding="utf-8",
    )
    rc_fatal = watch_run_perf.main(
        [
            str(fatal_log),
            "--interval",
            "0.05",
            "--max-seconds",
            "1.0",
            "--from-start",
            "--ignore-tags",
            "PERF_WARNING,HIGH_DATA_STALL",
        ]
    )
    assert rc_fatal == 1
