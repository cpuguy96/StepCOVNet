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


def test_nvidia_smi_csv_core_detection_and_boundaries() -> None:
    # Active GPU workload (2521/8192 MiB = 31% VRAM) sitting at 34% util flags LOW_GPU_UTIL.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB"
    )
    # Exact threshold boundaries: util 74 vs 75; used/total 0.70 (incl. IEEE-754 2.1/3.0) vs >0.70; total==0.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "74 %, 7000 MiB, 10000 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "75 %, 7000 MiB, 10000 MiB\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 2.1 GiB, 3.0 GiB\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 17203.2 MiB, 24576 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "74 %, 7001 MiB, 10000 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34 %, 9000 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 0 MiB\n"
    )
    # Dynamic active-VRAM floor: max(1024 MiB, 15% of total).
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34 %, 1023 MiB, 4096 MiB\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 1024 MiB, 4096 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34 %, 2000 MiB, 24576 MiB\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 4000 MiB, 24576 MiB\n"
    )
    # Decimal, GiB, CRLF, GPU prefix (with and without hint), [N/A], MiB/s, and unknown trailing column.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "GPU 0: 34.0 %, 2.5 GiB, 8.0 GiB\r\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "GPU 0: 34 %, 2521 MiB, 8192 MiB\n",
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "[N/A], [Not Supported], 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB/s\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB, 45.21 W\n"
    )


def test_nvidia_smi_memory_free_shell_segments_and_format_variants() -> None:
    # memory.free must NEVER false-positive via command_hint, bare nvidia-smi, or CSV header.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "68 %, 2192 MiB, 8192 MiB\n",
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv,noheader",
    )
    free_hdr_out = (
        "utilization.gpu [%], memory.free [MiB], memory.total [MiB]\n"
        "68 %, 2192 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(free_hdr_out)
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        free_hdr_out, command_hint="nvidia-smi --format=csv"
    )
    # Quoted/space --format nounits AND hintless header+nounits both work.
    for fmt_flag in (
        "--format=csv,noheader,nounits",
        '--format="csv,noheader,nounits"',
        "--format='csv,noheader,nounits'",
        "--format csv,noheader,nounits",
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            "34, 2521, 8192\n",
            command_hint=f"nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total {fmt_flag}",
        )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n34, 2521, 8192\n"
    )
    # Trailing power.draw column works cleanly when schema is declared in command_hint.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB, 45.21 W\n",
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader",
    )
    # Non-nvidia-smi commands mentioning nvidia-smi in args/paths never trigger.
    for non_smi in (
        "grep -h nvidia-smi logs/old.log",
        "cat logs/nvidia-smi_20261224.log",
        "git log --grep=nvidia-smi -n 1",
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            "34 %, 2521 MiB, 8192 MiB\n", command_hint=non_smi
        )
    # Compound shell segments stay isolated (no cross-contamination of echo, ls -l, or second query).
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "echo 'not memory.free'; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34, 2521, 8192\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader && "
            "nvidia-smi --query-gpu=name --format=csv,noheader,nounits"
        ),
    )
    # ls -l must NOT leak is_polled=True into a non-polled nvidia-smi snapshot (mean=77.5>=75).
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "95 %, 2521 MiB, 8192 MiB\n60 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "ls -l /tmp && "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    # Pure git diff context lines (leading space) stay quiet, while mixed diff + live nvidia-smi still fires.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "diff --git a/foo.txt b/foo.txt\n@@ -1,3 +1,3 @@\n 34 %, 2521 MiB, 8192 MiB\n"
    )
    # Leading-space diff context line stays quiet even without diff headers.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        " 34 %, 2521 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "diff --git a/foo.txt b/foo.txt\n@@ -1 +1 @@\n-old\n+new\n34 %, 2521 MiB, 8192 MiB\n"
    )


def test_nvidia_smi_idle_desktop_compute_apps_multi_gpu_and_polled_sawtooth() -> None:
    # Idle desktop GPU (0-26% util, 2.1-2.2 GiB / 8 GiB, zero compute PIDs) stays quiet.
    idle_poll = (
        "2026/12/24 22:06:01.000, 13 %, 2121 MiB, 8192 MiB\n"
        "2026/12/24 22:06:02.000, 20 %, 2180 MiB, 8192 MiB\n"
        "2026/12/24 22:06:03.000, 12 %, 2200 MiB, 8192 MiB\n"
        "2026/12/24 22:06:04.000, 26 %, 2195 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        idle_poll,
        command_hint="nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )
    # Explicitly querying compute apps with empty result proves idle GPU (even if DWM spikes to 35%).
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "35 %, 2200 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    # Active compute PID (standard, WDDM [N/A], 1-digit PID, non-Python binary, C+G/MIG table) flags 0% stall.
    for app_line in (
        "12345, python, 2400 MiB",
        "12345, python3.exe, [N/A]",
        "1, python3, 2400 MiB",
        "12345, /usr/local/bin/ffmpeg, 2400 MiB",
        "|    0   1   0    12345    C+G   python3          2000MiB |",
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            f"{app_line}\n0 %, 2521 MiB, 8192 MiB\n",
            command_hint=(
                "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
                "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
            ),
        )
    # Unitless non-nvidia-smi text must NOT spoof compute app detection.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "12, my python script, 0\n0 %, 1800 MiB, 8192 MiB\n"
    )
    # Multi-GPU polled: GPU 0 healthy (95%, 5000/8192) + GPU 1 idle desktop (2%, 1500/8192) -> quiet.
    multi_gpu_poll = (
        "2026/12/24 22:00:01.000, 95 %, 5000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:01.000, 2 %, 1500 MiB, 8192 MiB\n"
        "2026/12/24 22:00:02.000, 94 %, 5000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:02.000, 3 %, 1500 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        multi_gpu_poll,
        command_hint="nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )
    # Multi-GPU snapshot with active compute app on healthy GPU 0 + idle desktop GPU 1 -> quiet.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "12345, python, 6000 MiB\n95 %, 6000 MiB, 8192 MiB\n2 %, 1500 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    # Polled sawtooth (0% <-> 58%): mean 27.5% < 75% with active peak 58% -> triggers!
    sawtooth = (
        "2026/12/24 21:57:21.000, 0 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 21:57:22.000, 58 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 21:57:23.000, 0 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 21:57:24.000, 52 %, 2521 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        sawtooth,
        command_hint="nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )
    # -lms polling flag with 1 transient checkpoint dip (mean 82% >= 75%) -> quiet!
    lms_healthy = "\n".join(f"{u} %, 2521 MiB, 8192 MiB" for u in (95, 95, 30, 95, 95))
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        lms_healthy,
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader -lms 1000",
    )


def test_nvidia_smi_pre_invocation_stop_parallel_and_bg_e2e(
    tmp_path: pathlib.Path,
) -> None:
    tr = tmp_path / "smi_tr.jsonl"
    art = tmp_path / "smi_art"
    smi_used = (
        'nvidia-smi --query-gpu="utilization.gpu,memory.used,memory.total" '
        "--format=csv,noheader"
    )
    smi_free = (
        "nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total "
        "--format=csv,noheader"
    )
    # Parallel run_command calls (memory.free + double-encoded memory.used) + Stop block/clear.
    _write_transcript(
        tr,
        [
            {"step_index": 1, "type": "USER_INPUT", "source": "USER", "content": "run"},
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "id": "call-free",
                        "name": "run_command",
                        "arguments": {"CommandLine": smi_free},
                    },
                    {
                        "id": "call-used",
                        "name": "run_command",
                        "arguments": {"CommandLine": json.dumps(smi_used)},
                    },
                ],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "source": "MODEL",
                "content": (
                    "Command exited with code 0.\n\nCommand output:\n"
                    "68 %, 2192 MiB, 8192 MiB\n"
                ),
            },
            {
                "step_index": 4,
                "type": "GENERIC",
                "source": "MODEL",
                "content": (
                    "Command exited with code 0.\n\nCommand output:\n"
                    "34 %, 2521 MiB, 8192 MiB\n"
                ),
            },
        ],
    )
    res_pre = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-smi-e2e",
            "transcriptPath": str(tr),
            "artifactDirectoryPath": str(art),
        }
    )
    injected = res_pre.get("injectSteps", [])
    assert len(injected) == 1
    msg = str(injected[0]["systemMessage"]["systemMessage"])
    assert "step=4" in msg and "LOW_GPU_UTIL" in msg

    res_stop_block = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "conversationId": "conv-smi-e2e",
            "transcriptPath": str(tr),
            "artifactDirectoryPath": str(art),
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
        }
    )
    assert res_stop_block.get("decision") == "continue"
    assert "LOW_GPU_UTIL" in str(res_stop_block.get("reason", ""))

    # Background SYSTEM_MESSAGE inherits command_hint of launching task (memory.free stays quiet!).
    tr_bg = tmp_path / "smi_bg.jsonl"
    art_bg = tmp_path / "smi_bg_art"
    _write_transcript(
        tr_bg,
        [
            {"step_index": 1, "type": "USER_INPUT", "source": "USER", "content": "run"},
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "run_command", "arguments": {"CommandLine": smi_free}}
                ],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "source": "MODEL",
                "content": "Tool is running as a background task with task id: conv/task-99\n",
            },
            {
                "step_index": 4,
                "type": "SYSTEM_MESSAGE",
                "source": "SYSTEM",
                "content": (
                    'Task id "conv/task-99" finished with result:\n'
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
                "conversationId": "conv-smi-bg",
                "transcriptPath": str(tr_bg),
                "artifactDirectoryPath": str(art_bg),
            }
        )
        == {}
    )


def test_nvidia_smi_round3_audit_regressions(tmp_path: pathlib.Path) -> None:
    # 1. Exact SKILL.md:43 single-line for-loop command MUST monitor sawtooths & stalls.
    skill_cmd = (
        "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
        "for _ in 1 2 3 4 5 6; do "
        "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader; "
        "sleep 1; done"
    )
    sawtooth_with_app = (
        "12345, python, 2400 MiB\n"
        "2026/12/24 21:57:21.000, 0 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 21:57:22.000, 58 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 21:57:23.000, 0 %, 2521 MiB, 8192 MiB\n"
        "2026/12/24 21:57:24.000, 52 %, 2521 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        sawtooth_with_app, command_hint=skill_cmd
    )
    # 2. Echoed command / prefix lines mentioning utilization.gpu,memory.used,memory.total never crash.
    for echo_line in (
        "Command: nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv\n34 %, 2521 MiB, 8192 MiB\n",
        "foo utilization.gpu, memory.used, memory.total\n34 %, 2521 MiB, 8192 MiB\n",
        "GPU 0: utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n34 %, 2521 MiB, 8192 MiB\n",
        "note: utilization.gpu, memory.free, total\n34 %, 2521 MiB, 8192 MiB\n",
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(echo_line)

    # 3. Quoted executable path + quoted flags & None CommandLine in latest_tool_command_by_step.
    quoted_cmd = (
        '"/usr/bin/nvidia-smi" --query-gpu="utilization.gpu,memory.used,memory.total" '
        '--format="csv,noheader"'
    )
    tr_q = tmp_path / "smi_q.jsonl"
    _write_transcript(
        tr_q,
        [
            {"step_index": 1, "type": "USER_INPUT", "source": "USER", "content": "run"},
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "run_command",
                        "arguments": {"CommandLine": None},
                    },
                    {
                        "id": "c2",
                        "name": "run_command",
                        "arguments": {"CommandLine": quoted_cmd},
                    },
                ],
            },
            {"step_index": 3, "type": "GENERIC", "tool_call_id": "c1", "content": "ok"},
            {
                "step_index": 4,
                "type": "GENERIC",
                "source": "MODEL",
                "content": (
                    "Command exited with code 0.\n\nCommand output:\n"
                    "34 %, 2521 MiB, 8192 MiB\n"
                ),
            },
        ],
    )
    res_q = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-smi-q",
            "transcriptPath": str(tr_q),
            "artifactDirectoryPath": str(tmp_path / "art_q"),
        }
    )
    assert len(res_q.get("injectSteps", [])) == 1

    # 4. memory.free && nvidia-smi -L / --version stays quiet; non-3-col memory.free does not suppress used.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "68 %, 2192 MiB, 8192 MiB\nGPU 0: Device\n",
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv,noheader && nvidia-smi -L",
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\nDevice, 5000 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader && "
            "nvidia-smi --query-gpu=name,memory.free --format=csv,noheader"
        ),
    )

    # 5. Compute apps nounits / 2-col / 4-col all detect 0% stall.
    for app_cmd, app_row in (
        (
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits",
            "12345, python3, 2400",
        ),
        (
            "nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_gpu_memory --format=csv,noheader",
            "12345, GPU-abc, python3, 2400 MiB",
        ),
        (
            "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader",
            "12345, python3",
        ),
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            f"{app_row}\n0 %, 2521 MiB, 8192 MiB\n",
            command_hint=f"{app_cmd}; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        )

    # 6. Value-taking wrappers + empty quoted timeout arg + wsl wrapper.
    for wrapped in (
        "env -u CUDA_VISIBLE_DEVICES nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        "timeout -s TERM 30 nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        'timeout "" 30 nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader',
        "nice -n 10 nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        "sudo -u root nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        "wsl -d Ubuntu -e nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            "34 %, 2521 MiB, 8192 MiB\n", command_hint=wrapped
        )

    # 7. Compound grep + ISO-8601 timestamp AND git diff + nvidia-smi table row preserved.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "2026-12-24 21:57:21.000, 0 %, 2521 MiB, 8192 MiB\n"
        "2026-12-24 21:57:22.000, 58 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "ps aux | grep python; "
            "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "|    0   N/A  N/A    12345      C   python3         2000MiB |\n0 %, 2521 MiB, 8192 MiB\n",
        command_hint="git diff --stat; nvidia-smi",
    )

    # 8. Cross-turn background memory.free completion stays quiet!
    tr_xturn = tmp_path / "smi_xturn.jsonl"
    _write_transcript(
        tr_xturn,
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
                            "CommandLine": "nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv,noheader"
                        },
                    }
                ],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "content": "Tool is running as a background task with task id: conv/task-77.\n",
            },
            {
                "step_index": 4,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "turn2",
            },
            {
                "step_index": 5,
                "type": "SYSTEM_MESSAGE",
                "content": (
                    'Task id "conv/task-77" finished with result:\n'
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
                "conversationId": "conv-xturn",
                "transcriptPath": str(tr_xturn),
                "artifactDirectoryPath": str(tmp_path / "art_xturn"),
            }
        )
        == {}
    )

    # 9. Multi-GPU 1 ms timestamp skew, timestamp-less polled 2-GPU, and mostly-saturated single-dip series.
    skew_poll = (
        "2026/12/24 22:00:01.001, 95 %, 5000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:01.002, 2 %, 1500 MiB, 8192 MiB\n"
        "2026/12/24 22:00:02.001, 94 %, 5000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:02.002, 3 %, 1500 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        skew_poll,
        command_hint="nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )
    no_ts_2gpu = (
        "95 %, 5000 MiB, 8192 MiB\n"
        "2 %, 1500 MiB, 8192 MiB\n"
        "94 %, 5000 MiB, 8192 MiB\n"
        "3 %, 1500 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        no_ts_2gpu,
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )
    mostly_sat = (
        "2026/12/24 22:00:01.000, 95 %, 6000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:02.000, 95 %, 6000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:03.000, 95 %, 6000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:04.000, 95 %, 6000 MiB, 8192 MiB\n"
        "2026/12/24 22:00:05.000, 30 %, 5000 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        mostly_sat,
        command_hint="nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )
    # 10. -L (--list-gpus) must NOT set is_polled=True, and multi-used-query preserves earlier spec.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "GPU 0: NVIDIA Generic GPU (UUID: GPU-abc)\n"
        "95 %, 2521 MiB, 8192 MiB\n60 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi -L; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34, 2521, 8192\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )


def test_nvidia_smi_round19_audit_regressions() -> None:
    # 1. Headed 3-col memory.free does NOT exclude subsequent 3-col --query-compute-apps rows.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.free [MiB], memory.total [MiB]\n"
        "68 %, 2192 MiB, 8192 MiB\n12345, python3, 2400 MiB\n0, 0 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv; "
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; "
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.free [MiB], memory.total [MiB]\n68 %, 2192 MiB, 8192 MiB\n"
        "pid, process_name, used_gpu_memory [MiB]\n12345, python3, 2400 MiB\n"
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv; "
            "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv"
        ),
    )

    # 2. Hintless non-dotted GPU headers & MIG inventory never spoof compute apps on 0% idle GPU.
    for hdr, row in (
        ("index, pstate, serial", "1, P8, [Not Supported]"),
        ("index, display_active, display_mode", "1, Enabled, [N/A]"),
        ("index, gpu_uuid, gpu_serial", "1, MIG-abc-123, [N/A]"),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            f"{hdr}\n{row}\nutilization.gpu [%], memory.used [MiB], memory.total [MiB]\n0 %, 2200 MiB, 8192 MiB\n",
            command_hint="",
        )

    # 3. Unterminated quote fallback in command_hint does not crash.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\n",
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 'unclosed",
    )


def test_pre_invocation_fires_audit_thrash_guard_and_skips_eval_graders(
    tmp_path: pathlib.Path,
) -> None:
    """Emit [RSI-HOOK:AUDIT-THRASH] at >=3 blind-audit spawns in one turn; ignore eval graders."""
    transcript = tmp_path / "transcript.jsonl"

    def _audit_row(
        step: int, role: str, prompt: str, model: str = "Gemini Neon (High)"
    ) -> dict[str, object]:
        return {
            "type": "PLANNER_RESPONSE",
            "step_index": step,
            "tool_calls": [
                {
                    "name": "invoke_subagent",
                    "args": {"Model": model, "Role": role, "Prompt": prompt},
                }
            ],
        }

    rows: list[dict[str, object]] = [
        {"type": "USER_INPUT", "step_index": 1, "content": "fix gpu util"},
        _audit_row(2, "Grade beh-foo", "Grade this eval response"),
        _audit_row(3, "Codebase Researcher", "Read files", model="flash"),
        _audit_row(
            4, "GPU Guard Round-1 Auditor", "Audit tools/agent/rsi_nvidia_smi.py"
        ),
        _audit_row(
            5, "GPU Guard Round-2 Auditor", "Audit tools/agent/rsi_nvidia_smi.py"
        ),
        {"type": "PLANNER_RESPONSE", "step_index": 6, "tool_calls": ["not-a-dict"]},
        _audit_row(7, "Generic Helper", "Inspect metrics only"),
    ]
    transcript.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    payload = {
        "conversationId": "conv-thrash",
        "transcriptPath": str(transcript),
        "artifactDirectoryPath": str(tmp_path / "art"),
    }
    # Only 2 blind audits so far -> no thrash alert.
    assert rsi_hook.handle_pre_invocation(payload) == {}

    # 3rd blind audit triggers [RSI-HOOK:AUDIT-THRASH] once, then deduplicates until a 4th arrives.
    rows.append(_audit_row(8, "Round-3 Reviewer", "Run blind audit of tools/"))
    transcript.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    res = rsi_hook.handle_pre_invocation(payload)
    assert "injectSteps" in res
    msg = res["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[RSI-HOOK:AUDIT-THRASH step=8]" in msg
    assert "3 blind-audit rounds" in msg
    assert rsi_hook.handle_pre_invocation(payload) == {}

    # 4th blind audit fires again with updated count/step.
    rows.append(_audit_row(9, "Round-4 Auditor", "Check edge cases"))
    transcript.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    res2 = rsi_hook.handle_pre_invocation(payload)
    assert (
        "[RSI-HOOK:AUDIT-THRASH step=9]"
        in res2["injectSteps"][0]["systemMessage"]["systemMessage"]
    )
