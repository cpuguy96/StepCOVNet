from __future__ import annotations

import pathlib
import threading
import time

import pytest

from tools.campaign import watch_run_perf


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


def test_watch_run_perf_flags_nonzero_remote_exit_even_with_saved_locally(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "crash.log"
    log_file.write_text(
        "[colab-remote] Remote training completed with exit code 1.\n"
        "Saved locally: experiments/colab/foo/train.log\n",
        encoding="utf-8",
    )
    rc = watch_run_perf.watch_log(
        log_file, interval_s=0.05, max_seconds=1.0, from_start=True
    )
    assert rc == 1
    out = capsys.readouterr().out
    assert "REMOTE_EXIT_NONZERO" in out
    hits, lines, is_complete = watch_run_perf.scan_chunk(
        "Remote training completed with exit code 1.\nSaved locally: foo\n"
    )
    assert "REMOTE_EXIT_NONZERO" in hits
    assert len(lines) == 1
    assert not is_complete

    # Negative signal exit code (-9.) and unexpected runner death must also trigger.
    for msg in (
        "Remote training completed with exit code -9.\nSaved locally: bar\n",
        "ERROR: Remote runner process exited unexpectedly without train.done.\nSaved locally: baz\n",
    ):
        h_neg, l_neg, done_neg = watch_run_perf.scan_chunk(msg)
        assert "REMOTE_EXIT_NONZERO" in h_neg
        assert len(l_neg) == 1
        assert not done_neg

    # Split-chunk arrival: crash arrives first, Saved locally arrives in a later append.
    # from_start=True prevents any thread-scheduling race if append #1 runs before stat().
    split_log = tmp_path / "split_crash.log"
    split_log.write_text("", encoding="utf-8")

    def _append_split() -> None:
        time.sleep(0.04)
        with split_log.open("a", encoding="utf-8") as fh:
            fh.write("[colab-remote] Remote training completed with exit code -9.\n")
        time.sleep(0.06)
        with split_log.open("a", encoding="utf-8") as fh:
            fh.write("Saved locally: experiments/colab/foo/train.log\n")

    t = threading.Thread(target=_append_split, daemon=True)
    t.start()
    rc_split = watch_run_perf.watch_log(
        split_log, interval_s=0.05, max_seconds=3.0, from_start=True
    )
    t.join(timeout=2.0)
    assert rc_split == 1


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
    from tools.agent import rsi_hook_helpers

    diff_snippet = (
        '    slow_progress.write_text("[selection_aux] warmed 149/2243 songs (244.6s)")\n'
        'tests/tools/campaign/watch_run_perf_test.py: "[selection_aux] cache MISS (key=x, 4794.81s)"\n'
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
    from tools.agent import rsi_hook_helpers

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

    # OSError during initial stat() and loop stat() is tolerated (Py3.12-3.14 safe).
    with (
        mock.patch.object(
            watch_run_perf.pathlib.Path,
            "is_file",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            watch_run_perf.pathlib.Path,
            "stat",
            side_effect=OSError("transient stat error"),
            autospec=True,
        ),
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


def test_watch_run_perf_live_overtrain_mid_run_and_post_run_and_healthy(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Mid-run attach seeds ep 1..10 history; ep 11 triggers live OVERTRAIN_WARN.
    log_file = tmp_path / "s2a_live.log"
    initial_lines = [
        f"[ep {i:03d}/020] tr_ce=0.3 val_nll={v:.4f} (10.0s data=0.1s gpu=9.0s val=0.9s)"
        for i, v in enumerate(
            [
                0.49,
                0.4112,
                0.3917,
                0.3823,
                0.3744,
                0.3737,
                0.3767,
                0.3828,
                0.3893,
                0.3948,
            ],
            start=1,
        )
    ]
    log_file.write_text("\n".join(initial_lines) + "\n", encoding="utf-8")

    def _append_ep11() -> None:
        time.sleep(0.12)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(
                "[ep 011/020] tr_ce=0.25 val_nll=0.4001 "
                "(10.0s data=0.1s gpu=9.0s val=0.9s)\n"
            )

    t = threading.Thread(target=_append_ep11, daemon=True)
    t.start()
    rc = watch_run_perf.watch_log(
        log_file, interval_s=0.05, max_seconds=3.0, stall_seconds=2.0
    )
    t.join(timeout=2.0)
    assert rc == 1
    out = capsys.readouterr().out
    assert "OVERTRAIN_WARN" in out
    assert "[OVERTRAIN-WARN]" in out

    # Post-run tail waste caught on completion even when rel < 3% live threshold.
    post_file = tmp_path / "s2a_post.log"
    post_lines = [f"[ep {i:03d}/020] val_nll=0.3737" for i in range(1, 7)] + [
        f"[ep {i:03d}/020] val_nll=0.3830" for i in range(7, 21)
    ]
    post_file.write_text(
        "\n".join(post_lines)
        + "\n[colab-remote] Remote training completed with exit code 0.\n",
        encoding="utf-8",
    )
    assert (
        watch_run_perf.watch_log(
            post_file, interval_s=0.05, max_seconds=1.0, from_start=True
        )
        == 1
    )
    assert "OVERTRAIN_WARN" in capsys.readouterr().out

    # Healthy cosine/EMA run completes cleanly with exit 0.
    healthy_file = tmp_path / "healthy_ema.log"
    healthy_lines = [
        f"[ep {i:03d}/020] val_loss=0.9000 ema_val_loss={0.85 - 0.005 * i:.4f}"
        for i in range(1, 21)
    ]
    healthy_file.write_text(
        "\n".join(healthy_lines)
        + "\n[colab-remote] Remote training completed with exit code 0.\n",
        encoding="utf-8",
    )
    assert (
        watch_run_perf.watch_log(
            healthy_file, interval_s=0.05, max_seconds=1.0, from_start=True
        )
        == 0
    )


def test_watch_run_perf_chunk_boundaries_and_partial_lines(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Split mid-token ("val_" / "nll=0.4001") AND split before trailing "kind=" so an
    # improving primary metric on ep 11 suppresses a false live OVERTRAIN_WARN.
    split_ok = tmp_path / "split_kind_ok.log"
    base_vals = [
        0.49,
        0.4112,
        0.3917,
        0.3823,
        0.3744,
        0.3737,
        0.3767,
        0.3828,
        0.3893,
        0.3948,
    ]
    base_lines = [
        f"[ep {i:03d}/020] val_nll={v:.4f} kind={0.8500 - 0.001 * abs(i - 6):.4f}"
        for i, v in enumerate(base_vals, start=1)
    ]
    # Write WITHOUT trailing newline to cover pending_line initial seed branch.
    split_ok.write_text(
        "\n".join(base_lines) + "\n[ep 011/020] val_",
        encoding="utf-8",
    )

    def _finish_ep11_with_kind() -> None:
        time.sleep(0.06)
        with split_ok.open("a", encoding="utf-8") as fh:
            fh.write("nll=0.4001 ")
        time.sleep(0.06)
        with split_ok.open("a", encoding="utf-8") as fh:
            fh.write("kind=0.9000\n")

    t_ok = threading.Thread(target=_finish_ep11_with_kind, daemon=True)
    t_ok.start()
    rc_ok = watch_run_perf.watch_log(
        split_ok, interval_s=0.04, max_seconds=0.45, stall_seconds=0.0
    )
    t_ok.join(timeout=2.0)
    assert rc_ok == 0

    # Same split WITHOUT improving kind= MUST trigger OVERTRAIN_WARN once '\n' arrives.
    split_warn = tmp_path / "split_warn.log"
    split_warn.write_text("[ep 001/020] val_", encoding="utf-8")

    def _write_diverging_split() -> None:
        time.sleep(0.06)
        with split_warn.open("a", encoding="utf-8") as fh:
            fh.write("nll=0.4900\n" + "\n".join(base_lines[1:]) + "\n[ep 011/020] val_")
        time.sleep(0.06)
        with split_warn.open("a", encoding="utf-8") as fh:
            fh.write("nll=0.4001 kind=0.8400\n")

    t_w = threading.Thread(target=_write_diverging_split, daemon=True)
    t_w.start()
    rc_w = watch_run_perf.watch_log(
        split_warn, interval_s=0.04, max_seconds=2.0, stall_seconds=0.0
    )
    t_w.join(timeout=2.0)
    assert rc_w == 1
    assert "OVERTRAIN_WARN" in capsys.readouterr().out

    # OSError during initial read_bytes() attach is tolerated cleanly.
    from unittest import mock

    with mock.patch.object(
        watch_run_perf.pathlib.Path,
        "read_bytes",
        side_effect=OSError("attach read error"),
        autospec=True,
    ):
        assert (
            watch_run_perf.watch_log(
                split_ok, interval_s=0.04, max_seconds=0.05, stall_seconds=0.0
            )
            == 0
        )


def test_watch_run_perf_exits_one_immediately_on_nan_or_inf_loss(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "nan_run.log"
    log_file.write_text(
        "[ep 001/030] tr_ce=nan val_loss=nan ppl=nan acc=0.0000 "
        "(1071.0s data=0.5s gpu=1032.6s val=37.8s)\n",
        encoding="utf-8",
    )
    rc = watch_run_perf.watch_log(
        log_file, interval_s=0.05, max_seconds=1.0, from_start=True
    )
    assert rc == 1
    assert "NAN_OR_INF_LOSS" in capsys.readouterr().out

    # Split-chunk live append across a token boundary ("val_nll=-i" + "nf\n").
    split_log = tmp_path / "split_nan.log"
    split_log.write_text("[ep 001/010] val_nll=0.4500\n", encoding="utf-8")

    def _append_split_inf() -> None:
        time.sleep(0.05)
        with split_log.open("a", encoding="utf-8") as fh:
            fh.write("[ep 002/010] val_nll=-i")
        time.sleep(0.06)
        with split_log.open("a", encoding="utf-8") as fh:
            fh.write("nf kind=0.0000\n")

    t = threading.Thread(target=_append_split_inf, daemon=True)
    t.start()
    rc_split = watch_run_perf.watch_log(
        split_log, interval_s=0.04, max_seconds=2.0, stall_seconds=0.0
    )
    t.join(timeout=2.0)
    assert rc_split == 1
    assert "NAN_OR_INF_LOSS" in capsys.readouterr().out

    # Negative split-chunk test: partial reads ending at "loss=inf" / "val_loss=nan"
    # before "o\n" / "-safe\n" must NOT false-positive on EOF.
    benign_split = tmp_path / "benign_split.log"
    benign_split.write_text("[ep 001/010] val_loss=0.5000\n", encoding="utf-8")

    def _append_benign_split() -> None:
        time.sleep(0.05)
        with benign_split.open("a", encoding="utf-8") as fh:
            fh.write("status loss=inf")
        time.sleep(0.06)
        with benign_split.open("a", encoding="utf-8") as fh:
            fh.write("o val_loss=nan")
        time.sleep(0.06)
        with benign_split.open("a", encoding="utf-8") as fh:
            fh.write("-safe\nRemote training completed with exit code 0.\n")

    t_ok = threading.Thread(target=_append_benign_split, daemon=True)
    t_ok.start()
    rc_ok = watch_run_perf.watch_log(
        benign_split, interval_s=0.04, max_seconds=2.0, stall_seconds=0.0
    )
    t_ok.join(timeout=2.0)
    assert rc_ok == 0
