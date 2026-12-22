from __future__ import annotations

import pathlib
import threading
import time

import pytest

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


def test_watch_run_perf_forbids_tag_suppression_flags(
    tmp_path: pathlib.Path,
) -> None:
    log_file = tmp_path / "run.log"
    log_file.write_text("", encoding="utf-8")
    for flag in ("--ignore-tags", "--suppress-tags", "--skip-perf-warnings"):
        with pytest.raises(SystemExit) as exc_info:
            watch_run_perf.main([str(log_file), flag, "PERF_WARNING"])
        assert exc_info.value.code == 2
    src = pathlib.Path(watch_run_perf.__file__).read_text(encoding="utf-8")
    for forbidden in ("--ignore-tags", "--suppress-tags", "--skip-perf"):
        assert forbidden not in src


def test_watch_run_perf_exits_one_on_tpu_xla_oom(
    tmp_path: pathlib.Path, capsys
) -> None:
    log_file = tmp_path / "tpu_oom.log"
    log_file.write_text(
        "ExecutionTask failed: RESOURCE_EXHAUSTED: RuntimeProgramAllocationFailure\n",
        encoding="utf-8",
    )
    rc = watch_run_perf.watch_log(
        log_file, interval_s=0.05, max_seconds=1.0, from_start=True
    )
    assert rc == 1
    out = capsys.readouterr().out
    assert "OOM_OR_SIGKILL" in out


def test_watch_run_perf_flags_slow_aux_warmup_but_allows_healthy_l4(
    tmp_path: pathlib.Path, capsys
) -> None:
    slow_progress = tmp_path / "tpu_slow_aux.log"
    slow_progress.write_text(
        "[selection_aux] warmed 149/2243 songs (244.6s)\n", encoding="utf-8"
    )
    assert (
        watch_run_perf.watch_log(
            slow_progress, interval_s=0.05, max_seconds=1.0, from_start=True
        )
        == 1
    )
    assert "SLOW_AUX_WARMUP" in capsys.readouterr().out

    slow_miss = tmp_path / "tpu_slow_miss.log"
    slow_miss.write_text(
        "[selection_aux] cache MISS (key=b04275acdd54, charts=8182, steps=3490861, "
        "core_saved=True, pooled_saved=True, 4794.81s)\n",
        encoding="utf-8",
    )
    assert (
        watch_run_perf.watch_log(
            slow_miss, interval_s=0.05, max_seconds=1.0, from_start=True
        )
        == 1
    )
    assert "SLOW_AUX_WARMUP" in capsys.readouterr().out

    healthy_l4 = tmp_path / "l4_healthy_aux.log"
    healthy_l4.write_text(
        "[selection_aux] warmed 2243/2243 songs (163.9s)\n"
        "[selection_aux] cache MISS (key=b04275acdd54, charts=8182, steps=3490861, "
        "core_saved=True, pooled_saved=True, 207.52s)\n"
        "[colab-remote] Remote training completed with exit code 0.\n",
        encoding="utf-8",
    )
    assert (
        watch_run_perf.watch_log(
            healthy_l4, interval_s=0.05, max_seconds=1.0, from_start=True
        )
        == 0
    )

    # Unconditional >600s stall on done<50 or done==total (disk cache disabled).
    extreme_low_done = tmp_path / "extreme_stall.log"
    extreme_low_done.write_text(
        "[selection_aux] warmed 25/2243 songs (650.0s)\n", encoding="utf-8"
    )
    assert (
        watch_run_perf.watch_log(
            extreme_low_done, interval_s=0.05, max_seconds=1.0, from_start=True
        )
        == 1
    )
    assert "SLOW_AUX_WARMUP" in capsys.readouterr().out

    # Quoted Python literals in diffs/greps/tracebacks must NOT false-positive.
    from tools import rsi_hook_helpers

    diff_snippet = (
        '    slow_progress.write_text("[selection_aux] warmed 149/2243 songs (244.6s)")\n'
        'tests/tools/watch_run_perf_test.py: "[selection_aux] cache MISS (key=x, 4794.81s)"\n'
    )
    assert "SLOW_AUX_WARMUP" not in rsi_hook_helpers.detect_anomalies_in_text(
        diff_snippet
    )
    # ReDoS guard: malformed 20k-digit line must return in <50ms.
    t0 = time.monotonic()
    assert "SLOW_AUX_WARMUP" not in rsi_hook_helpers.detect_anomalies_in_text(
        "[selection_aux] cache MISS (" + "1" * 20000
    )
    assert (time.monotonic() - t0) < 0.05


def test_watch_log_numbers_multiple_warnings_with_all_addressed_prompt(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Multi-warning chunks enumerate [1/N]..[N/N] so secondary warnings are not dropped."""
    multi_log = tmp_path / "multi_warn.log"
    multi_log.write_text(
        "[ep 019/030] tr_loss=0.90 (577.8s data=386.1s gpu=191.6s val=0.0s)\n"
        "[PERF WARNING] epoch 19: CPU data stall 386.1s/577.8s (66.8% > 15%)\n"
        "[PERF WARNING] epoch 19: TPU steady-state step time 191.6s > 110.0s\n",
        encoding="utf-8",
    )
    assert (
        watch_run_perf.watch_log(
            multi_log, interval_s=0.05, max_seconds=1.0, from_start=True
        )
        == 1
    )
    out = capsys.readouterr().out
    assert "[1/3]" in out and "[2/3]" in out and "[3/3]" in out
    assert "Address ALL 3 anomaly line(s)" in out

    # >10 anomaly lines report total count and explicit truncation notice.
    many_log = tmp_path / "many_warn.log"
    many_log.write_text(
        "".join(f"[PERF WARNING] epoch {i}: test warning\n" for i in range(1, 13)),
        encoding="utf-8",
    )
    assert (
        watch_run_perf.watch_log(
            many_log, interval_s=0.05, max_seconds=1.0, from_start=True
        )
        == 1
    )
    out_many = capsys.readouterr().out
    assert "[1/12]" in out_many and "[10/12]" in out_many
    assert "(+2 more anomaly line(s) truncated" in out_many
    assert "Address ALL 12 anomaly line(s)" in out_many

    # Broken newline inside cache MISS must not match across lines.
    from tools import rsi_hook_helpers

    assert "SLOW_AUX_WARMUP" not in rsi_hook_helpers.detect_anomalies_in_text(
        "[selection_aux] cache MISS (key=x,\n700.0s)\n"
    )


def test_watch_log_edge_branches(tmp_path: pathlib.Path) -> None:
    from unittest import mock

    # Missing file times out cleanly with stall_seconds=0.
    missing = tmp_path / "missing.log"
    assert (
        watch_run_perf.watch_log(
            missing, interval_s=0.05, max_seconds=0.05, stall_seconds=0.0
        )
        == 0
    )
    # Truncation resets offset, non-anomaly chunk continues, and OSError is tolerated.
    log_file = tmp_path / "trunc.log"
    log_file.write_text("0123456789\n", encoding="utf-8")

    def _shrink() -> None:
        time.sleep(0.06)
        log_file.write_text("hi\n", encoding="utf-8")

    t = threading.Thread(target=_shrink, daemon=True)
    t.start()
    assert (
        watch_run_perf.watch_log(
            log_file, interval_s=0.05, max_seconds=0.25, stall_seconds=0.0
        )
        == 0
    )
    t.join(timeout=2.0)

    # OSError during stat/open is tolerated.
    real_stat = pathlib.Path.stat
    stat_calls = {"n": 0}

    def _stat_flaky(self: pathlib.Path, *, follow_symlinks: bool = True) -> object:
        stat_calls["n"] += 1
        if stat_calls["n"] in (2, 4):
            raise OSError("transient stat error")
        return real_stat(self, follow_symlinks=follow_symlinks)

    with mock.patch.object(
        watch_run_perf.pathlib.Path,
        "stat",
        side_effect=_stat_flaky,
        autospec=True,
    ):
        assert (
            watch_run_perf.watch_log(
                log_file, interval_s=0.05, max_seconds=0.05, stall_seconds=0.0
            )
            == 0
        )
    # main() happy path.
    assert (
        watch_run_perf.main(
            [
                str(log_file),
                "--interval",
                "0.05",
                "--max-seconds",
                "0.05",
                "--stall-seconds",
                "0",
            ]
        )
        == 0
    )
    # scan_chunk with mixed lines (non-anomaly + anomaly).
    hits, lines, done = watch_run_perf.scan_chunk("normal line\n[PERF WARNING] x\n")
    assert hits and len(lines) == 1 and not done
