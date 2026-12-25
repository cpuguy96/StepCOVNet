from __future__ import annotations

import json
import pathlib
from typing import Any

from tools.agent import rsi_hook


def _write_transcript(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows),
        encoding="utf-8",
    )


def test_nvidia_smi_round4_audit_regressions(tmp_path: pathlib.Path) -> None:
    # 1. Cross-turn prior watcher must NOT suppress WATCH-TRAINING for a new turn's training job.
    tr_w = tmp_path / "smi_watch.jsonl"
    _write_transcript(
        tr_w,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "turn1",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "arguments": {
                            "CommandLine": "python3 scripts/watch_run_perf.py logs/old.log"
                        },
                    }
                ],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "content": "Command exited with code 0.",
            },
            {
                "step_index": 4,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "turn2",
            },
            {
                "step_index": 5,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "arguments": {
                            "CommandLine": "python3 scripts/train_selection.py 2>&1 | tee logs/new.log"
                        },
                    }
                ],
            },
            {
                "step_index": 6,
                "type": "GENERIC",
                "content": (
                    "Tool is running as a background task with task id: conv/t2\n"
                    "Task logs are available at: file:///tmp/new.log\n"
                ),
            },
        ],
    )
    res_w = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-watch-xturn",
            "transcriptPath": str(tr_w),
            "artifactDirectoryPath": str(tmp_path / "art_w"),
        }
    )
    msgs_w = [
        str(s["systemMessage"]["systemMessage"]) for s in res_w.get("injectSteps", [])
    ]
    assert any("WATCH-TRAINING" in m for m in msgs_w)

    # 2. Idle GPU-query rows (with index 0, nounits, or 2-col) must NEVER spoof compute processes.
    for out_txt, cmd in (
        (
            "0, 12 %, 2200 MiB, 8192 MiB\n",
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader",
        ),
        (
            "2026/12/24 22:00:01.000, 0, 0 %, 2200 MiB, 8192 MiB\n",
            "nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader",
        ),
        (
            "0, 2200, 8192\n",
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits",
        ),
        (
            "0, 12 %, 2200 MiB, 8192 MiB\n",
            "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; "
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader",
        ),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            out_txt, command_hint=cmd
        )

    # 3. Echoed commands / prose with commas before utilization.gpu must NOT hijack headers.
    for spoof in (
        "Command: nvidia-smi --query-gpu=name,utilization.gpu,memory.free,memory.total --format=csv\n34 %, 2521 MiB, 8192 MiB\n",
        "Command: nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv\n34 %, 2521 MiB, 8192 MiB\n",
        "note: x, utilization.gpu, memory.used, memory.total\n34 %, 2521 MiB, 8192 MiB\n",
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(spoof)

    # 4. Nested bash -lc / wsl bash -lc compound scripts re-split cleanly.
    nested_skill = (
        "wsl -d Ubuntu bash -lc "
        "'nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
        "for _ in 1 2 3 4; do "
        "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader; "
        "sleep 1; done'"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "12345, python, 2400 MiB\n"
        "2026/12/24 21:57:21.000, 0 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 21:57:22.000, 58 %, 2521 MiB, 8192 MiB\n",
        command_hint=nested_skill,
    )

    # 5. Wrapper flags/env assignments never leak; command -v ignored; sudo --user handled.
    for cmd in (
        "sudo -h myhost nvidia-smi",
        "sudo --user root nvidia-smi",
        'env FOO="x -L y" nvidia-smi',
        'env FOO="--query-gpu=utilization.gpu,memory.free,memory.total" nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader',
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            "34 %, 2521 MiB, 8192 MiB\n", command_hint=cmd
        )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\n", command_hint="command -v nvidia-smi"
    )

    # 6. Combined GPU N: + timestamp in either order preserves GPU key under tick reordering.
    reordered_gpu = (
        "2026/12/24 22:00:01.000, GPU 0: 95 %, 5000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:01.000, GPU 1: 2 %, 1500 MiB, 8192 MiB\n"
        "2026/12/24 22:00:02.000, GPU 1: 3 %, 1500 MiB, 8192 MiB\n"
        "2026/12/24 22:00:02.000, GPU 0: 94 %, 5000 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(reordered_gpu)

    # 7. grep matching ISO-8601 [PERF WARNING] in old.log stays filtered (not exempted).
    assert "PERF_WARNING" not in rsi_hook.detect_anomalies_in_text(
        "2026-12-24 21:57:21.000 [PERF WARNING] something\n",
        command_hint="grep 'PERF WARNING' logs/old.log",
    )

    # 8. Task IDs with internal dots and surrounding quotes preserve cross-turn command_hint.
    tr_dot = tmp_path / "smi_dot.jsonl"
    _write_transcript(
        tr_dot,
        [
            {"step_index": 1, "type": "USER_INPUT", "source": "USER", "content": "t1"},
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "arguments": {
                            "CommandLine": "nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv,noheader"
                        },
                    }
                ],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "content": 'Tool is running as a background task with task id: "conv/task.1".\n',
            },
            {"step_index": 4, "type": "USER_INPUT", "source": "USER", "content": "t2"},
            {
                "step_index": 5,
                "type": "SYSTEM_MESSAGE",
                "content": (
                    'Task id "conv/task.1" finished with result:\n'
                    "Command exited with code 0.\n\nCommand output:\n"
                    "68 %, 2192 MiB, 8192 MiB\n"
                ),
            },
        ],
    )
    assert (
        rsi_hook.dispatch_hook(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-dot",
                "transcriptPath": str(tr_dot),
                "artifactDirectoryPath": str(tmp_path / "art_dot"),
            }
        )
        == {}
    )

    # 9. .099/.100 boundary tick clustering AND timestamp-less for-loop single dip stay quiet.
    boundary_skew = (
        "2026/12/24 22:00:01.099, 95 %, 5000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:01.100, 2 %, 1500 MiB, 8192 MiB\n"
        "2026/12/24 22:00:02.099, 94 %, 5000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:02.100, 3 %, 1500 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        boundary_skew,
        command_hint="nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )
    for_loop_dip = "\n".join(f"{u} %, 2521 MiB, 8192 MiB" for u in (95, 95, 30, 95, 95))
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        for_loop_dip,
        command_hint=(
            "for _ in 1 2 3 4 5; do "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; "
            "sleep 1; done"
        ),
    )


def test_nvidia_smi_round5_audit_regressions(tmp_path: pathlib.Path) -> None:
    # 1. Spaced --query-gpu="..." and --format="..." parsed directly from argv tokens.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "68 %, 2192 MiB, 8192 MiB\n",
        command_hint=(
            'nvidia-smi --query-gpu="utilization.gpu, memory.free, memory.total" --format=csv,noheader && '
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34, 2521, 8192\n",
        command_hint='nvidia-smi --query-gpu="utilization.gpu, memory.used, memory.total" --format="csv, noheader, nounits"',
    )

    # 2. Multi-GPU index>=1 rows from non-used --query-gpu queries must NOT spoof compute apps.
    for out_txt, cmd in (
        (
            "1, NVIDIA Generic GPU, 2200 MiB\n0 %, 2200 MiB, 8192 MiB\n",
            "nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        ),
        (
            "1, GeForce Generic GPU\n0 %, 2200 MiB, 8192 MiB\n",
            "nvidia-smi --query-gpu=index,name --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        ),
        (
            "1, GPU-abc123\n0 %, 2200 MiB, 8192 MiB\n",
            "nvidia-smi --query-gpu=index,gpu_uuid --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        ),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            out_txt, command_hint=cmd
        )

    # 3. Multi-line and compound-body for loops preserve is_polled=True across segments.
    dip_rows = "\n".join(f"{u} %, 2521 MiB, 8192 MiB" for u in (95, 95, 30, 95, 95))
    for loop_cmd in (
        "for _ in 1 2 3 4 5; do\n  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader\n  sleep 1\ndone",
        "for _ in 1 2 3 4 5; do echo tick; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; sleep 1; done",
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            dip_rows, command_hint=loop_cmd
        )

    # 4. bash -eo pipefail -c / -ec / wsl bash -elc re-split cleanly.
    for sh_cmd in (
        "bash -eo pipefail -c 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'",
        "bash -ec 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'",
        "wsl -d Ubuntu bash -elc 'echo ok; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'",
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            "34 %, 2521 MiB, 8192 MiB\n", command_hint=sh_cmd
        )

    # 5. Comma ISO-8601 [PERF WARNING] stays grep-filtered, while compound grep + ISO nounits nvidia-smi fires.
    assert "PERF_WARNING" not in rsi_hook.detect_anomalies_in_text(
        "2026-12-24 21:57:21.000, [PERF WARNING] data=18% > 15%\n",
        command_hint="grep 'PERF WARNING' logs/old.log",
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "2026-12-24 21:57:21.000, 34, 2521, 8192\n",
        command_hint=(
            "grep foo logs/a.log; "
            "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits"
        ),
    )

    # 6. Single-GPU -lms 100 sawtooth (uniform 100ms spacing) is NOT swallowed as 2-GPU ticks.
    fast_sawtooth = (
        "12345, python3, 2521 MiB\n"
        "2026/12/24 22:00:01.000, 0 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 22:00:01.100, 95 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 22:00:01.200, 0 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 22:00:01.300, 95 %, 2521 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        fast_sawtooth,
        command_hint=(
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
            "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader -lms 100"
        ),
    )

    # 7-9. command -pv/-pV, schema-guided `timestamp, GPU N:`, diff-context free header, no-space unit, bare prefix.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\n", command_hint="command -pv nvidia-smi"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "2026/12/24 22:00:01.000, GPU 0: 34 %, 2521 MiB, 8192 MiB\n",
        command_hint="nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader",
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        " utilization.gpu [%], memory.free [MiB], memory.total [MiB]\n34 %, 2521 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu[%], memory.used[MiB], memory.total[MiB]\n34, 2521, 8192\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "x, utilization.gpu, memory.free, memory.total\n34 %, 2521 MiB, 8192 MiB\n"
    )

    # 10. Parenthesized task id `(conv/task.2)` and USER_INPUT clearing prior-turn last_cmd.
    tr_p = tmp_path / "smi_paren.jsonl"
    _write_transcript(
        tr_p,
        [
            {"step_index": 1, "type": "USER_INPUT", "source": "USER", "content": "t1"},
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "arguments": {
                            "CommandLine": "nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv,noheader"
                        },
                    }
                ],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "content": "Tool is running as a background task with task id: (conv/task.2)\n",
            },
            {"step_index": 4, "type": "USER_INPUT", "source": "USER", "content": "t2"},
            {
                "step_index": 5,
                "type": "SYSTEM_MESSAGE",
                "content": (
                    'Task id "conv/task.2" finished with result:\n'
                    "Command exited with code 0.\n\nCommand output:\n"
                    "68 %, 2192 MiB, 8192 MiB\n"
                ),
            },
            {
                "step_index": 6,
                "type": "GENERIC",
                "content": "Command exited with code 0.\n\nCommand output:\n34 %, 2521 MiB, 8192 MiB\n",
            },
        ],
    )
    res_p = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-paren",
            "transcriptPath": str(tr_p),
            "artifactDirectoryPath": str(tmp_path / "art_p"),
        }
    )
    msgs_p = [
        str(s["systemMessage"]["systemMessage"]) for s in res_p.get("injectSteps", [])
    ]
    assert len(msgs_p) == 1 and "step=6" in msgs_p[0] and "LOW_GPU_UTIL" in msgs_p[0]


def test_nvidia_smi_round6_audit_regressions() -> None:
    # 1. Unrecognized non-used --query-gpu cols & low-PID container apps never drop real compute apps.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "GeForce Generic GPU, 550.54, 45.00 W\n12345, python3, 2400 MiB\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=name,driver_version,power.draw --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "0, NVIDIA Generic GPU, 2521 MiB\n1, python3, 2400 MiB\n0 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 2. Multi-line loop closes cleanly (no leaked is_polled=True) and `echo do`/`echo done` do not corrupt depth.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "95 %, 5000 MiB, 8192 MiB\n60 %, 5000 MiB, 8192 MiB\n",
        command_hint=(
            "for f in a b; do\n  echo $f\ndone\n"
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "95 %, 5000 MiB, 8192 MiB\n60 %, 5000 MiB, 8192 MiB\n",
        command_hint="echo do; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
    )
    dip_rows = "\n".join(f"{u} %, 2521 MiB, 8192 MiB" for u in (95, 95, 30, 95, 95))
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        dip_rows,
        command_hint=(
            "for _ in 1 2 3 4 5; do echo done; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; "
            "sleep 1; done"
        ),
    )

    # 3. Compound grep -n + live timestamp nvidia-smi never false-positives on historical grep lines.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "logs/old.log:12:2026/12/24 10:00:00.000, 34 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 22:00:01.000, 95 %, 6000 MiB, 8192 MiB\n",
        command_hint=(
            "grep -n '34 %' logs/old.log; "
            "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 4. bash --login / --noprofile --norc -c supported cleanly.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\n",
        command_hint="bash --login -c 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'",
    )


def test_nvidia_smi_round15_audit_regressions() -> None:
    # 1. Headed unit-requiring used query inherits allow_nounits=False so chained noheader,nounits rows never spoof.
    for other_q, other_row in (
        ("temperature.gpu,clocks.current.sm,clocks.max.sm", "55, 1500, 2500"),
        ("temperature.gpu,memory.used,memory.total", "55, 2521, 8192"),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            f"utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
            f"95 %, 6000 MiB, 8192 MiB\n{other_row}\n",
            command_hint=(
                "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv; "
                f"nvidia-smi --query-gpu={other_q} --format=csv,noheader,nounits"
            ),
        )

    # 2. Declared 1-col memory.free / utilization.memory (with units) do NOT swallow real compute PIDs.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "5671 MiB\n12345\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=memory.free --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "42 %\n456\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.memory --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 3. index,timestamp excluded from pid,timestamp; companion columns validated even when used_gpu_memory present.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "0, 2026/12/24 22:00:01.000\n1, 2026/12/24 22:00:01.000\n"
        "0 %, 2200 MiB, 8192 MiB\n0 %, 2200 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=index,timestamp --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid,timestamp --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    for app_cols, bad_row in (
        ("pid,gpu_uuid,used_gpu_memory", "1, ok, 2200 MiB"),
        ("pid,gpu_bus_id,used_gpu_memory", "1, not-a-bus, 2200 MiB"),
        ("pid,gpu_name,used_gpu_memory", "1, not-a-gpu, 2200 MiB"),
        ("pid,timestamp,used_gpu_memory", "1, not-a-ts, 2200 MiB"),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            f"{bad_row}\n0 %, 2200 MiB, 8192 MiB\n",
            command_hint=(
                f"nvidia-smi --query-compute-apps={app_cols} --format csv,noheader; "
                "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
            ),
        )
    # Non-matching timestamp row in other_gpu_specs still allows real pid,timestamp compute app.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "0, not-a-ts\n12345, 2026/12/24 22:00:01.000\n0 %, 2200 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=index,timestamp --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid,timestamp --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 4. Headed used query + same-width noheader colliding query blocks that width (even with safe 4-col sibling).
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "95 %, 4000 MiB, 8192 MiB\n42 %, 4000 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv; "
            "nvidia-smi --query-gpu=utilization.memory,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "95 %, 4000 MiB, 8192 MiB\n42 %, 4000 MiB, 8192 MiB\n"
        "0, 34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv; "
            "nvidia-smi --query-gpu=utilization.memory,memory.used,memory.total --format=csv,noheader; "
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 5. Same-width different-order noheader used & non-colliding 4-col sibling alongside 3-col headed collision.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "95 %, 6000 MiB, 8192 MiB\n2521 MiB, 8192 MiB, 34 %\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv && "
            "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.free [MiB], memory.total [MiB]\n68 %, 2192 MiB, 8192 MiB\n"
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n95 %, 6000 MiB, 8192 MiB\n"
        "0, 34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv && "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv && "
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 6. Inherently unitless numeric cols + 1 memory.* col requires header for nounits used query.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "95, 6000, 8192\n"
        "temperature.gpu, memory.used [MiB], encoder.stats.averageLatency\n"
        "55, 2521 MiB, 8192\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,nounits; "
            "nvidia-smi --query-gpu=temperature.gpu,memory.used,encoder.stats.averageLatency --format=csv"
        ),
    )


def test_nvidia_smi_round16_audit_regressions() -> None:
    # 1. --query-compute-apps aliases `name` and `gpu_serial` (FN + FP guards).
    for app_q, app_row in (
        ("pid,name", "12345, python3"),
        ("pid,gpu_serial", "12345, 1652822012345"),
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            f"{app_row}\n34 %, 2521 MiB, 8192 MiB\n",
            command_hint=(
                f"nvidia-smi --query-compute-apps={app_q} --format=csv,noheader; "
                "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
            ),
        )
    for app_q, bad_row in (
        ("pid,name,used_gpu_memory", "1, 99 %, 2400 MiB"),
        ("pid,gpu_serial,used_gpu_memory", "1, 99 %, 2400 MiB"),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            f"{bad_row}\n0 %, 2200 MiB, 8192 MiB\n",
            command_hint=(
                f"nvidia-smi --query-compute-apps={app_q} --format=csv,noheader; "
                "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
            ),
        )

    # 2. Non-percentage >=2 memory.* headers clear without swallowing chained noheader used rows.
    for hdr_q, hdr_line, row_line in (
        (
            "name,memory.used,memory.total",
            "name, memory.used [MiB], memory.total [MiB]",
            "NVIDIA Generic GPU, 2521 MiB, 8192 MiB",
        ),
        (
            "name,memory.free,memory.total",
            "name, memory.free [MiB], memory.total [MiB]",
            "NVIDIA Generic GPU, 5671 MiB, 8192 MiB",
        ),
        (
            "temperature.gpu,memory.used,memory.total",
            "temperature.gpu, memory.used [MiB], memory.total [MiB]",
            "55, 2521 MiB, 8192 MiB",
        ),
    ):
        out_txt = f"{hdr_line}\n{row_line}\n34 %, 2521 MiB, 8192 MiB\n"
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            out_txt,
            command_hint=(
                f"nvidia-smi --query-gpu={hdr_q} --format=csv && "
                "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
            ),
        )
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(out_txt)

    # 3. Declared pstate/driver_version/fan.speed/clocks/power/status/serial rows never spoof compute apps.
    for other_q, fmt, app_q, other_row in (
        ("index,pstate", "csv,noheader", "pid,process_name", "1, P8"),
        (
            "index,pstate,memory.used",
            "csv,noheader",
            "pid,process_name,used_gpu_memory",
            "1, P8, 2200 MiB",
        ),
        (
            "index,driver_version,memory.used",
            "csv,noheader",
            "pid,process_name,used_gpu_memory",
            "1, 550.54.15, 2200 MiB",
        ),
        ("index,display_active", "csv,noheader", "pid,process_name", "1, Enabled"),
        ("index,serial", "csv,noheader", "pid,gpu_serial", "1, 1652822012345"),
        ("fan.speed", "csv,noheader,nounits", "pid", "35"),
        ("clocks.current.sm", "csv,noheader,nounits", "pid", "210"),
        ("clocks.current.sm", "csv,noheader", "pid", "[N/A]"),
        ("power.draw", "csv,noheader,nounits", "pid", "45"),
        ("power.draw", "csv,noheader", "pid", "[Not Supported]"),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            f"{other_row}\n0 %, 2200 MiB, 8192 MiB\n",
            command_hint=(
                f"nvidia-smi --query-gpu={other_q} --format={fmt}; "
                f"nvidia-smi --query-compute-apps={app_q} --format=csv,noheader; "
                "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
            ),
        )

    # 4. Safe unit-requiring headed used query survives alongside dropped same-width nounits sibling.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "34 %, 2521 MiB, 8192 MiB\n55, 1500, 2500\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,nounits; "
            "nvidia-smi --query-gpu=temperature.gpu,clocks.current.sm,clocks.max.sm --format=csv,noheader,nounits"
        ),
    )


def test_nvidia_smi_round17_audit_regressions() -> None:
    # 1. Real driver N/A, [N/A], deprecation sentinels, float temp, and WDDM bare N/A memory.
    for other_q, cell in (
        ("index,temperature.memory", "N/A"),
        ("index,display_mode", "[Requested functionality has been deprecated]"),
        ("index,ecc.mode.current", "[N/A]"),
        ("index,vbios_version", "94.02.42.C0.01"),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            f"0, {cell}\n1, {cell}\n0 %, 2200 MiB, 8192 MiB\n0 %, 2200 MiB, 8192 MiB\n",
            command_hint=(
                f"nvidia-smi --query-gpu={other_q} --format=csv,noheader; "
                "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; "
                "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
            ),
        )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "index, memory.free [MiB], fan.speed [%], memory.total [MiB]\n"
        "1, 2192 MiB, [N/A], 8192 MiB\n0 %, 2200 MiB, 8192 MiB\n",
        command_hint="",
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "12345, python3.exe, N/A\n0 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 2. Dropped 3-col nounits header never inherits allow_nounits=True from an unrelated 4-col sibling.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "95, 4000, 8192\n4000 MiB, 8192 MiB, 95 %\n"
        "NVIDIA Generic GPU, 95, 4000, 8192\n55, 1500, 2500\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,nounits; "
            "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader; "
            "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits; "
            "nvidia-smi --query-gpu=temperature.gpu,clocks.current.sm,clocks.max.sm --format=csv,noheader,nounits"
        ),
    )


def test_nvidia_smi_round18_audit_regressions() -> None:
    # 1. Hintless / user-pasted headed non-used GPU tables never spoof compute-app fallback on 0% idle GPU.
    for hdr, row in (
        ("index, pstate, memory.used [MiB]", "1, P8, 2200 MiB"),
        ("index, driver_version, memory.used [MiB]", "1, 550.54.15, 2200 MiB"),
        ("index, display_active, memory.used [MiB]", "1, Enabled, 2200 MiB"),
        ("index, vbios_version, memory.used [MiB]", "1, 94.02.42.C0.01, 2200 MiB"),
        (
            "index, memory.free [MiB], pstate, memory.total [MiB]",
            "1, 2192 MiB, P8, 8192 MiB",
        ),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            f"{hdr}\n{row}\nutilization.gpu [%], memory.used [MiB], memory.total [MiB]\n0 %, 2200 MiB, 8192 MiB\n",
            command_hint="",
        )

    # 2. Tight _SERIAL_CELL_RE never swallows low-PID container python3 when serial is queried.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "0, 1652822012345, 2200 MiB\n1, python3, 2400 MiB\n0 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=index,serial,memory.used --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 3. Executables starting with `gpu_` or `pid` at col 0 are not dropped as header lines.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "gpu_worker, 2400 MiB\n0 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 4. Simple command substitutions $(nvidia-smi ...) and backticks `nvidia-smi ...`.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "68 %, 2192 MiB, 8192 MiB\n+---+\n| NVIDIA-SMI |\n",
        command_hint='x=$(nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv,noheader); echo "$x"; nvidia-smi',
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\n",
        command_hint="x=`nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader`; echo $x",
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\n",
        command_hint="echo $(date)",
    )
