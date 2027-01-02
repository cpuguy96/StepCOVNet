from __future__ import annotations

from tools.agent import rsi_hook
from tools.agent import rsi_hook_helpers as rh
from tools.agent import rsi_nvidia_smi as smi
from tools.agent import rsi_nvidia_smi_cmd as smi_cmd


def test_shell_payload_and_segment_unwrapping_branches() -> None:
    # _extract_shell_c_payload: --, value opts, +o/+O/+e, -o/-e/-c without arg, plain positional.
    assert smi_cmd._extract_shell_c_payload(["-e"], 0) is None
    assert smi_cmd._extract_shell_c_payload(["--", "-c", "nvidia-smi"], 0) is None
    assert (
        smi_cmd._extract_shell_c_payload(["-o", "pipefail", "-c", "nvidia-smi"], 0)
        == "nvidia-smi"
    )
    assert (
        smi_cmd._extract_shell_c_payload(["+o", "pipefail", "+e", "-e", "-c"], 0)
        is None
    )
    assert smi_cmd._extract_shell_c_payload(["+x", "script.sh"], 0) is None
    assert (
        smi_cmd._extract_shell_c_payload(["-O", "extglob", "-c", "nvidia-smi"], 0)
        == "nvidia-smi"
    )

    # _extract_nvidia_smi_segments: malformed quote fallback, empty tokens, command -- / -p, exec -- / -a / -l,
    # wrapper empty token / -- / env assign / non-opt break, shell without payload.
    assert smi_cmd._extract_nvidia_smi_segments("  ;  ") == []
    assert (
        smi_cmd._extract_nvidia_smi_segments("nvidia-smi --query-gpu='unclosed") != []
    )
    assert smi_cmd._extract_nvidia_smi_segments("command -p -- nvidia-smi") != []
    assert smi_cmd._extract_nvidia_smi_segments("command -p nvidia-smi") != []
    assert smi_cmd._extract_nvidia_smi_segments("exec -a smi -l -- nvidia-smi") != []
    assert smi_cmd._extract_nvidia_smi_segments("exec -l nvidia-smi") != []
    assert (
        smi_cmd._extract_nvidia_smi_segments('FOO=1 "" env "" BAR=2 -- nvidia-smi')
        != []
    )
    assert smi_cmd._extract_nvidia_smi_segments("env -i nvidia-smi") != []
    assert smi_cmd._extract_nvidia_smi_segments("env -i") == []
    assert smi_cmd._extract_nvidia_smi_segments("then nvidia-smi") != []
    assert smi_cmd._extract_nvidia_smi_segments("wsl -- bash -e script.sh") == []
    assert smi_cmd._extract_nvidia_smi_segments("done; nvidia-smi") != []
    assert (
        smi_cmd._extract_nvidia_smi_segments("for i in 1; do\n  echo hi\ndone\ndone")
        == []
    )
    assert smi_cmd._extract_nvidia_smi_segments("timeout -k 5 10 nvidia-smi") != []
    assert smi_cmd._extract_nvidia_smi_segments("timeout foo nvidia-smi") == []


def test_parse_smi_argv_and_schema_branches() -> None:
    # Space-separated --query-gpu, --query-compute-apps (with & without cols), --format with & without nounits, -l without num.
    sch = smi_cmd.parse_command_schema(
        "nvidia-smi --query-compute-apps pid,process_name; "
        "nvidia-smi --query-compute-apps --format csv,noheader,nounits; "
        "nvidia-smi --query-gpu utilization.gpu,memory.used,memory.total --format csv,noheader -l; "
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
    )
    assert sch.allowed and sch.queried_compute_apps and len(sch.compute_app_specs) == 2

    # Poll flag variants: -l without number, -l=2, -l2, --loop=1.5, -lms=250, -lms250, bare table polled.
    assert smi_cmd._try_parse_poll_flag(["nvidia-smi", "-l"], 1) == (True, None, 1)
    assert smi_cmd._try_parse_poll_flag(["nvidia-smi", "-l=2"], 1) == (True, 2000.0, 1)
    assert smi_cmd._try_parse_poll_flag(["nvidia-smi", "-l=bad"], 1) == (True, None, 1)
    assert smi_cmd._try_parse_poll_flag(["nvidia-smi", "-l2"], 1) == (True, 2000.0, 1)
    assert smi_cmd._try_parse_poll_flag(["nvidia-smi", "-lms=250"], 1) == (
        True,
        250.0,
        1,
    )
    assert smi_cmd._try_parse_poll_flag(["nvidia-smi", "-lms250"], 1) == (
        True,
        250.0,
        1,
    )
    assert smi_cmd._try_parse_poll_flag(["nvidia-smi", "--loop", "1"], 1) == (
        True,
        1000.0,
        2,
    )
    assert smi_cmd._try_parse_poll_flag(["nvidia-smi", "--unknown"], 1) == (
        False,
        None,
        1,
    )

    # Bare table polled with poll_ms vs query-compute-apps only (not allowed).
    bare_p = smi_cmd.parse_command_schema("nvidia-smi -l 1")
    assert bare_p.allowed and bare_p.is_polled and bare_p.poll_ms == 1000.0
    bare_np = smi_cmd.parse_command_schema("nvidia-smi --id=0")
    assert bare_np.allowed and not bare_np.is_polled and bare_np.poll_ms is None
    only_apps = smi_cmd.parse_command_schema(
        "nvidia-smi --query-compute-apps=pid,process_name"
    )
    assert not only_apps.allowed and only_apps.queried_compute_apps


def test_nvidia_smi_header_other_gpu_and_grouping_branches() -> None:
    # _parse_header_line: non-ambig GPU headers -> "clear"; non-smi header -> "none".
    assert smi._parse_header_line("utilization.gpu [%], name") == (
        "clear",
        None,
        ("utilization.gpu", "name"),
    )
    assert smi._parse_header_line("utilization.gpu [%], memory.used [MiB]") == (
        "clear",
        None,
        ("utilization.gpu", "memory.used"),
    )

    # _matches_other_gpu_query: index>64 / non-digit, bad uuid, bad pci.bus_id, bad memory, bad util, [N/A] memory/util, bad name.
    def _og(*cols: str, nounits: bool = False) -> tuple[smi_cmd.OtherGpuSpec, ...]:
        return (smi_cmd.OtherGpuSpec(cols, nounits),)

    assert not smi._matches_other_gpu_query(
        ["99", "NVIDIA Generic GPU"], _og("index", "name")
    )
    assert not smi._matches_other_gpu_query(["0", "bad-uuid"], _og("index", "gpu_uuid"))
    assert not smi._matches_other_gpu_query(
        ["0", "bad-bus"], _og("index", "pci.bus_id")
    )
    assert smi._matches_other_gpu_query(
        ["0", "00000000:02:00.0"], _og("index", "pci.bus_id")
    )
    assert not smi._matches_other_gpu_query(
        ["0", "notmem"], _og("index", "memory.used")
    )
    assert not smi._matches_other_gpu_query(
        ["0", "notpct"], _og("index", "utilization.gpu")
    )
    assert smi._matches_other_gpu_query(
        ["0", "[N/A]", "[Not Supported]"],
        _og("index", "memory.used", "utilization.gpu"),
    )
    assert not smi._matches_other_gpu_query(["0", "python3"], _og("index", "name"))
    assert not smi._matches_other_gpu_query(["only_one"], _og("index", "name"))

    # _detect_compute_app: blank/header lines, bad process_name, missing mem unit when !allow_nounits, pid+gpu_uuid.
    spec_strict = (
        smi_cmd.ComputeAppSpec(("pid", "process_name", "used_gpu_memory"), False),
    )
    assert not smi._detect_compute_app(
        "\npid, process_name, used_gpu_memory\n123, 99%, 100 MiB\n123, python3, 100\n",
        spec_strict,
        (),
        exclude_line_indices=set(),
    )
    spec_uuid = (smi_cmd.ComputeAppSpec(("pid", "gpu_uuid"), False),)
    assert smi._detect_compute_app(
        "123, GPU-abc\n", spec_uuid, (), exclude_line_indices=set()
    )
    spec_empty = (smi_cmd.ComputeAppSpec((), False),)
    assert not smi._detect_compute_app(
        "123, bad\n", spec_empty, (), exclude_line_indices=set()
    )
    assert smi._detect_compute_app(
        "123, python3, 500 MiB\n", spec_empty, (), exclude_line_indices=set()
    )
    spec_pid_only = (smi_cmd.ComputeAppSpec(("pid", "foo"), False),)
    assert not smi._detect_compute_app(
        "123, bar\n", spec_pid_only, (), exclude_line_indices=set()
    )

    # _parse_schema_row: leading space, short row, multi-file grep index `file:0`, bad pct/mem, util>100, missing unit.
    assert (
        smi._parse_schema_row(
            " 34 %, 2521 MiB, 8192 MiB", (0, 1, 2), None, allow_nounits=False
        )
        is None
    )
    assert (
        smi._parse_schema_row("34 %, 2521 MiB", (0, 1, 2), None, allow_nounits=False)
        is None
    )
    assert (
        smi._parse_schema_row(
            "logs/a.log:0, 34 %, 2521 MiB, 8192 MiB",
            (1, 2, 3),
            0,
            allow_nounits=False,
            gpu_col_kind="index",
        )
        is None
    )
    assert (
        smi._parse_schema_row(
            "34 %, 2521 MiB, 8192 MiB", (0, 1, 2), None, allow_nounits=False
        )
        is not None
    )
    assert (
        smi._parse_schema_row(
            "bad, 2521 MiB, 8192 MiB", (0, 1, 2), None, allow_nounits=False
        )
        is None
    )
    assert (
        smi._parse_schema_row("34, 2521, 8192", (0, 1, 2), None, allow_nounits=False)
        is None
    )
    assert (
        smi._parse_schema_row(
            "150 %, 2521 MiB, 8192 MiB", (0, 1, 2), None, allow_nounits=False
        )
        is None
    )
    assert (
        smi._parse_schema_row(
            "not-a-ts, 34 %, 2521 MiB, 8192 MiB",
            (1, 2, 3),
            None,
            allow_nounits=False,
            ts_col_idx=0,
        )
        is None
    )
    row_pref = smi._parse_schema_row(
        "0, GPU 0: 34 %, 2521 MiB, 8192 MiB", (1, 2, 3), 0, allow_nounits=False
    )
    assert row_pref is not None and row_pref.gpu_key == "0" and row_pref.util == 34.0

    # Hintless util > 100 and invalid timestamp parsing.
    assert not smi.has_low_nvidia_smi_util("150 %, 2521 MiB, 8192 MiB\n")
    assert smi._ts_to_epoch_sec("9999-99-99 99:99:99") is None

    # _group_samples_by_gpu: mixed gpu_key with None, invalid timestamps inside multi-GPU ticks,
    # single-tick multi-GPU (no inter_gaps), polled single-GPU with low VRAM (<1024 MiB), polled even-count same-VRAM.
    s_bad_ts = [
        smi._Sample(34.0, 2521.0, 8192.0, "9999-99-99 99:99:99", None),
        smi._Sample(34.0, 2521.0, 8192.0, "2026/12/24 22:00:01.000", None),
    ]
    grps, ts_flag = smi._group_samples_by_gpu(s_bad_ts, is_polled=True, poll_ms=None)
    assert len(grps) == 1 and ts_flag
    # Single multi-GPU tick (no inter_gaps):
    s_one_tick = [
        smi._Sample(95.0, 5000.0, 8192.0, "2026/12/24 22:00:01.000", None),
        smi._Sample(2.0, 1500.0, 8192.0, "2026/12/24 22:00:01.002", None),
    ]
    grps2, _ = smi._group_samples_by_gpu(s_one_tick, is_polled=False, poll_ms=None)
    assert len(grps2) == 2
    # Mixed invalid-ts tick between two valid multi-GPU ticks (covers empty tick_times in inter_gaps):
    s_mixed_tick = [
        smi._Sample(95.0, 5000.0, 8192.0, "2026/12/24 22:00:01.000", None),
        smi._Sample(2.0, 1500.0, 8192.0, "2026/12/24 22:00:01.002", None),
        smi._Sample(95.0, 5000.0, 8192.0, "9999-99-99 99:99:99", None),
        smi._Sample(95.0, 5000.0, 8192.0, "2026/12/24 22:00:02.000", None),
        smi._Sample(2.0, 1500.0, 8192.0, "2026/12/24 22:00:02.002", None),
    ]
    grps_mix, _ = smi._group_samples_by_gpu(s_mixed_tick, is_polled=False, poll_ms=None)
    assert len(grps_mix) == 2
    # Fast-polled single GPU with jitter (intra=0.14s, inter=0.16s -> min_inter <= 2*max_intra -> no split):
    s_jitter = [
        smi._Sample(30.0, 2521.0, 8192.0, "2026/12/24 22:00:01.000", None),
        smi._Sample(35.0, 2521.0, 8192.0, "2026/12/24 22:00:01.140", None),
        smi._Sample(32.0, 2521.0, 8192.0, "2026/12/24 22:00:01.300", None),
    ]
    grps_jit, _ = smi._group_samples_by_gpu(s_jitter, is_polled=False, poll_ms=None)
    assert len(grps_jit) == 1
    # Single-GPU polled with free-headroom failure (mean VRAM < 1024 MiB) & saturated sibling helper.
    assert not smi.has_low_nvidia_smi_util(
        "2026/12/24 22:00:01.000, 34 %, 200 MiB, 8192 MiB\n"
        "2026/12/24 22:00:02.000, 34 %, 200 MiB, 8192 MiB\n"
    )
    assert smi._is_busy_or_saturated([smi._Sample(30.0, 7000.0, 8192.0, None, None)])
    assert not smi._is_busy_or_saturated(
        [smi._Sample(30.0, 2500.0, 8192.0, None, None)]
    )
    # Timestamp-less polled single GPU with 4 identical-VRAM sawtooth rows (must NOT split into 2 GPUs).
    assert smi.has_low_nvidia_smi_util(
        "0 %, 2521 MiB, 8192 MiB\n58 %, 2521 MiB, 8192 MiB\n0 %, 2521 MiB, 8192 MiB\n52 %, 2521 MiB, 8192 MiB\n",
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )
    # Multi-GPU mixed header/free-then-used sequence.
    assert smi.has_low_nvidia_smi_util(
        "utilization.gpu [%], memory.free [MiB], memory.total [MiB]\n"
        "68 %, 2192 MiB, 8192 MiB\n"
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "34 %, 2521 MiB, 8192 MiB\n"
    )
    # Multi-GPU header with explicit index column + require_header skipping pre-header row.
    assert smi.has_low_nvidia_smi_util(
        "68 %, 2192 MiB, 8192 MiB\n"
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv && "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv"
        ),
    )


def test_latest_tool_command_by_step_edge_branches() -> None:
    rows = [
        {
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                "not-a-dict",
                {"name": "run_command", "args": "not-a-dict"},
                {
                    "id": "k1",
                    "name": "run_command",
                    "arguments": {"CommandLine": "echo 1"},
                },
                {
                    "id": "k2",
                    "name": "run_command",
                    "arguments": {"CommandLine": "echo 2"},
                },
            ],
        },
        # Out-of-order match on k2 (tests loop skipping non-matching p_cid == k1) + duplicate k2 (not in pending_cmds)
        {"step_index": 2, "type": "GENERIC", "tool_call_id": "k2", "content": "ok"},
        {"step_index": 9, "type": "GENERIC", "tool_call_id": "k2", "content": "ok"},
        # Match on k1
        {
            "step_index": 3,
            "type": "GENERIC",
            "tool_call_id": "k1",
            "content": "Tool is running as a background task with task id: ...\n",
        },
        # Non-int step_index & empty pending_cmds fallback to last_cmd
        {"step_index": "bad", "type": "GENERIC", "content": "ok"},
        {"step_index": 4, "type": "GENERIC", "content": "ok"},
        {"step_index": 5, "type": "GENERIC", "content": "ok"},
        # SYSTEM_MESSAGE with unknown task id and non-task content
        {
            "step_index": 6,
            "type": "SYSTEM_MESSAGE",
            "content": 'Task id "unknown" finished with result:\nok',
        },
        {"step_index": 7, "type": "SYSTEM_MESSAGE", "content": "plain notice"},
        {"step_index": 8, "type": "OTHER", "content": "ignored"},
    ]
    cmap = rh.latest_tool_command_by_step(rows)
    assert cmap[2] == "echo 2"
    assert cmap[3] == "echo 1"
    assert 6 not in cmap and 7 not in cmap
    # Verify detect_anomalies_in_text SLOW_AUX_WARMUP branch and _unquote_cmd_arg(None).
    assert rh._unquote_cmd_arg(None) == ""
    assert "SLOW_AUX_WARMUP" in rsi_hook.detect_anomalies_in_text(
        "[selection_aux] cache MISS (700.0s)\n"
    )


def test_nvidia_smi_round8_audit_regressions() -> None:
    # 1. Header-driven `index` column sets gpu_col_is_index=True (blocks grep `file:0,` spoof).
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "0, 95 %, 6000 MiB, 8192 MiB\n"
        "logs/old_smi.log:0, 34 %, 2521 MiB, 8192 MiB\n",
        command_hint='nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv; grep -H "34 %" logs/old_smi.log',
    )

    # 2. POSIX bash/sh `-c --`, `-co pipefail`, and `-c -e` payload extraction.
    for cmd in (
        "bash -c -- 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'",
        "bash -co pipefail 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'",
        "bash -c -e 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'",
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            "34 %, 2521 MiB, 8192 MiB\n", command_hint=cmd
        )

    # 3. Non-used nvidia-smi CSV header (`memory.reserved`) clears stale `"used"` header_spec.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "95 %, 6000 MiB, 8192 MiB\n"
        "utilization.gpu [%], memory.reserved [MiB], memory.total [MiB]\n"
        "34 %, 2521 MiB, 8192 MiB\n"
    )

    # 4. Explicit compute-app specs suppress 3/4-col fallback AND pci.bus_id rows are excluded.
    for apps_q in (
        "--query-compute-apps=pid,process_name",
        "--query-compute-apps=pid,process_name,used_gpu_memory",
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            "1, 00000000:02:00.0, 2200 MiB\n0 %, 2200 MiB, 8192 MiB\n",
            command_hint=(
                f"nvidia-smi --query-gpu=index,pci.bus_id,memory.used --format=csv,noheader; "
                f"nvidia-smi {apps_q} --format=csv,noheader; "
                f"nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
            ),
        )


def test_nvidia_smi_round9_audit_regressions() -> None:
    # 1. Non-utilization.gpu CSV headers (utilization.memory, fan.speed, temperature.gpu+memory.free)
    # never false-positive standalone, chained after healthy used header, or chained noheader.
    for out_txt in (
        "utilization.memory [%], memory.used [MiB], memory.total [MiB]\n42 %, 4000 MiB, 8192 MiB\n",
        "fan.speed [%], memory.used [MiB], memory.total [MiB]\n45 %, 4000 MiB, 8192 MiB\n",
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "95 %, 6000 MiB, 8192 MiB\n"
        "temperature.gpu, memory.free [MiB], memory.total [MiB]\n"
        "55, 2192 MiB, 8192 MiB\n",
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "95 %, 4000 MiB, 8192 MiB\n"
        "utilization.memory [%], memory.used [MiB], memory.total [MiB]\n"
        "42 %, 4000 MiB, 8192 MiB\n",
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(out_txt)
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "95 %, 4000 MiB, 8192 MiB\n42 %, 4000 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.memory,memory.used,memory.total --format=csv,noheader"
        ),
    )
    # Compute-app header (no dotted GPU metric column) stays "none" and does not mute live GPU rows.
    assert smi._parse_header_line("pid, process_name, used_gpu_memory [MiB]") == (
        "none",
        None,
        None,
    )

    # 2. Compound grep + pci.bus_id CSV row is preserved (not stripped by GREP_LISTING_LINE_RE).
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "00000000:01:00.0, 34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "ps aux | grep python; "
            "nvidia-smi --query-gpu=pci.bus_id,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 3. Combined -oc/-oec/-Oc shell flags, single `-` end-of-options, and `timeout -- <dur>` unwrapping.
    for cmd in (
        "bash -oc pipefail 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'",
        "bash -oec pipefail 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'",
        "bash -Oc extglob 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'",
        "timeout -- 30 nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        "timeout -k 5 -- 30 nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            "34 %, 2521 MiB, 8192 MiB\n", command_hint=cmd
        )
    assert smi_cmd._extract_shell_c_payload(["-", "-c", "nvidia-smi"], 0) is None
    assert smi_cmd._extract_nvidia_smi_segments("timeout -- foo nvidia-smi") == []


def test_nvidia_smi_round10_audit_regressions() -> None:
    # 1. Non-colliding memory.used/memory.total (2-col or non-pct name col) must NOT mute noheader used rows.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "2521 MiB, 8192 MiB\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "NVIDIA Generic GPU, 2521 MiB, 8192 MiB\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 2. Shape-ambiguous noheader query chained with bare `nvidia-smi` must NOT false-positive.
    for col, row in (
        ("utilization.memory", "42 %, 4000 MiB, 8192 MiB"),
        ("fan.speed", "45 %, 4000 MiB, 8192 MiB"),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            f"{row}\n+---+\n| NVIDIA-SMI |\n",
            command_hint=f"nvidia-smi --query-gpu={col},memory.used,memory.total --format=csv,noheader; nvidia-smi",
        )

    # 3. Subsequent non-utilization/non-memory --query-gpu CSV header clears stale nounits used header_spec.
    clocks_followup = (
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "95, 6000, 8192\n"
        "temperature.gpu, clocks.current.sm [MHz], clocks.max.sm [MHz]\n"
        "55, 1200, 2100\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(clocks_followup)
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        clocks_followup,
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,nounits; "
            "nvidia-smi --query-gpu=temperature.gpu,clocks.current.sm,clocks.max.sm --format=csv,nounits"
        ),
    )


def test_nvidia_smi_round11_audit_regressions() -> None:
    # 1. Chained nounits numeric GPU query (`temperature.gpu,clocks.*`) must NOT false-positive.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "95, 6000, 8192\n55, 1200, 2100\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits; "
            "nvidia-smi --query-gpu=temperature.gpu,clocks.current.sm,clocks.max.sm --format=csv,noheader,nounits"
        ),
    )

    # 2. noheader used query followed by headed memory.free query keeps valid LOW_GPU_UTIL sample.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\nname, memory.free [MiB]\nNVIDIA Generic GPU, 5671 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader && "
            "nvidia-smi --query-gpu=name,memory.free --format=csv"
        ),
    )

    # 3. 3-GPU / 4-GPU and heterogeneous-VRAM 2-GPU timestamp-less polled runs stay quiet when 1 GPU is healthy.
    three_gpu = (
        "95 %, 6000 MiB, 8192 MiB\n2 %, 1500 MiB, 8192 MiB\n3 %, 1500 MiB, 8192 MiB\n"
        "94 %, 6020 MiB, 8192 MiB\n2 %, 1510 MiB, 8192 MiB\n3 %, 1505 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        three_gpu,
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )
    hetero_2gpu = (
        "95 %, 5000 MiB, 24576 MiB\n2 %, 5000 MiB, 8192 MiB\n"
        "94 %, 5010 MiB, 24576 MiB\n3 %, 5005 MiB, 8192 MiB\n"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        hetero_2gpu,
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )
    # Single-GPU polled with 6 rows of varying VRAM still fires (hits spread > 256 skip branch).
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "10 %, 2000 MiB, 8192 MiB\n40 %, 3500 MiB, 8192 MiB\n15 %, 2100 MiB, 8192 MiB\n"
        "45 %, 4000 MiB, 8192 MiB\n20 %, 2200 MiB, 8192 MiB\n50 %, 4500 MiB, 8192 MiB\n",
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader -l 1",
    )

    # 4. grep -H filename-prefixed lines rejected for uuid, pci.bus_id, and col-0 gpu_name.
    for col, bad_prefix, good_val in (
        ("uuid", "logs/old.log:GPU-abc", "GPU-abc"),
        ("pci.bus_id", "logs/old.log:00000000:01:00.0", "00000000:01:00.0"),
        ("gpu_name", "logs/old.log:NVIDIA Generic GPU", "NVIDIA Generic GPU"),
    ):
        assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
            f"{bad_prefix}, 34 %, 2521 MiB, 8192 MiB\n{good_val}, 95 %, 6000 MiB, 8192 MiB\n",
            command_hint=(
                f'grep -H "34 %" logs/old.log; '
                f"nvidia-smi --query-gpu={col},utilization.gpu,memory.used,memory.total --format=csv,noheader"
            ),
        )
    # Direct invalid pci.bus_id cell (without grep stripping) also returns None.
    assert (
        smi._parse_schema_row(
            "not-a-pci, 34 %, 2521 MiB, 8192 MiB",
            (1, 2, 3),
            0,
            allow_nounits=False,
            gpu_col_kind="pci",
        )
        is None
    )

    # 5. _detect_compute_app validates gpu_uuid/gpu_name values (no `1, ok` spoof).
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "1, ok\n0 %, 2200 MiB, 8192 MiB\n",
        command_hint=(
            'echo "1, ok"; nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader; '
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "1234, NVIDIA Generic GPU\n0 %, 2200 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-compute-apps=pid,gpu_name --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 6. stdbuf and fractional `timeout .5` wrapper unwrapping.
    for cmd in (
        "stdbuf -oL nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        "timeout .5 nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            "34 %, 2521 MiB, 8192 MiB\n", command_hint=cmd
        )


def test_nvidia_smi_round12_audit_regressions() -> None:
    # 1. Headed 2-col free/other query before a 3-col noheader used query resets skip mode on width change.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "name, memory.free [MiB]\nNVIDIA Generic GPU, 5671 MiB\n\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=name,memory.free --format=csv && "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "name, temperature.gpu\nNVIDIA Generic GPU, 55\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=name,temperature.gpu --format=csv && "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 2. PCI bus ID never spoofs a compute process name under hintless fallback.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "1, 00000000:02:00.0, 2200 MiB\n0 %, 2200 MiB, 8192 MiB\n",
        command_hint="",
    )


def test_nvidia_smi_round13_audit_regressions() -> None:
    # 1. memory.reserved & memory.free,memory.used queries never false-positive with bare or noheader used.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "34 %, 2521 MiB, 8192 MiB\n+---+\n| NVIDIA-SMI |\n",
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.reserved,memory.total --format=csv,noheader; nvidia-smi",
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "60 %, 1192 MiB, 7000 MiB\n+---+\n| NVIDIA-SMI |\n",
        command_hint="nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.used --format=csv,noheader; nvidia-smi",
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "95 %, 6000 MiB, 8192 MiB\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.reserved,memory.total --format=csv,noheader"
        ),
    )

    # 2. --query-compute-apps with pid, pid+gpu_bus_id, or pid+timestamp detects active compute apps.
    for apps_cols, app_row in (
        ("pid,gpu_bus_id", "12345, 00000000:01:00.0"),
        ("pid", "12345"),
        ("pid,timestamp", "12345, 2026/12/24 22:00:01.000"),
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            f"{app_row}\n34 %, 2521 MiB, 8192 MiB\n",
            command_hint=(
                f"nvidia-smi --query-compute-apps={apps_cols} --format=csv,noheader; "
                f"nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
            ),
        )

    # 3. 3-col non-colliding headed GPU query before 3-col noheader used query does NOT drop used rows.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "name, driver_version, temperature.gpu\nNVIDIA Generic GPU, 550.54, 55\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=name,driver_version,temperature.gpu --format=csv && "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    # 3-col ambig headed memory.free query still skips matching-width free rows and resets on 4-col used row.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.free [MiB], memory.total [MiB]\n68 %, 2192 MiB, 8192 MiB\n\n"
        "0, 34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.free,memory.total --format=csv && "
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 4. grep -H filename prefix rejected for col-0 power.draw / temperature.gpu / pstate,
    # and invalid pci.bus_id rows are rejected when pci.bus_id is the GPU key column.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "logs/old.log:45.21 W, 34 %, 2521 MiB, 8192 MiB\n45.21 W, 95 %, 6000 MiB, 8192 MiB\n",
        command_hint=(
            'grep -H "34 %" logs/old.log; '
            "nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "not-a-pci-bus, 34 %, 2521 MiB, 8192 MiB\n00000000:01:00.0, 95 %, 6000 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=pci.bus_id,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "not-a-uuid, 34 %, 2521 MiB, 8192 MiB\nGPU-abc123, 95 %, 6000 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # Round-14 edge cases:
    # 5. 3+/4+ col headed non-memory metric queries clear header without skipping subsequent same-width used rows.
    for hdr_q, hdr_line, data_line, used_q, used_line in (
        (
            "temperature.gpu,power.draw,fan.speed",
            "temperature.gpu, power.draw [W], fan.speed [%]",
            "55, 45.21 W, 30 %",
            "utilization.gpu,memory.used,memory.total",
            "34 %, 2521 MiB, 8192 MiB",
        ),
        (
            "index,temperature.gpu,power.draw,fan.speed",
            "index, temperature.gpu, power.draw [W], fan.speed [%]",
            "0, 55, 45.21 W, 30 %",
            "index,utilization.gpu,memory.used,memory.total",
            "0, 34 %, 2521 MiB, 8192 MiB",
        ),
    ):
        assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
            f"{hdr_line}\n{data_line}\n{used_line}\n",
            command_hint=(
                f"nvidia-smi --query-gpu={hdr_q} --format=csv && "
                f"nvidia-smi --query-gpu={used_q} --format=csv,noheader"
            ),
        )

    # 6. Same-width non-% + memory.{used,total} noheader does NOT block unit-requiring used query,
    #    but DOES require header when chained with nounits used query.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "0, 2521 MiB, 8192 MiB\n34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader && "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "0, 2521 MiB, 8192 MiB\n95, 6000, 8192\n",
        command_hint=(
            "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader && "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits"
        ),
    )

    # 7. Col-0 pci.bus_id validated even when index/uuid is the chosen gpu_col_idx.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "logs/old.log:000a:01:00.0, 0, 34 %, 2521 MiB, 8192 MiB\n"
        "000a:01:00.0, 0, 95 %, 6000 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=pci.bus_id,index,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 8. Headed used query does not shadow subsequent different-width noheader used query.
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "95 %, 6000 MiB, 8192 MiB\n0, 34 %, 2521 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv && "
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )

    # 9. Declared 1-col temperature.gpu / count does not spoof --query-compute-apps=pid,
    #    while real compute PID (>150) alongside temperature.gpu still triggers.
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "55\n0 %, 2200 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "55\n12345\n0 %, 2200 MiB, 8192 MiB\n",
        command_hint=(
            "nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader; "
            "nvidia-smi --query-compute-apps=pid --format=csv,noheader; "
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
        ),
    )


def test_rsi_nvidia_smi_rows_submodule_facade_parity() -> None:
    from tools.agent import rsi_nvidia_smi_rows as rows

    assert smi.NVIDIA_SMI_CSV_UTIL_RE is rows.NVIDIA_SMI_CSV_UTIL_RE
    assert smi.SmiSample is rows.SmiSample and smi._Sample is rows.SmiSample
    assert smi.to_mib is rows.to_mib
    assert smi.parse_header_line is rows.parse_header_line
    assert smi.matches_other_gpu_query is rows.matches_other_gpu_query
    assert smi.detect_compute_app is rows.detect_compute_app
    assert smi.parse_schema_row is rows.parse_schema_row
    assert smi.extract_samples is rows.extract_samples
