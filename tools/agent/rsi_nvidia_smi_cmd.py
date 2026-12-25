"""Shell command and argv schema parser for ``tools.agent.rsi_nvidia_smi``."""

from __future__ import annotations

import dataclasses
import pathlib
import re
import shlex

from tools.agent.rsi_shell_parse import split_shell_segments

_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_SHELL_PREFIX_KEYWORDS = frozenset(
    {
        "then",
        "else",
        "elif",
        "while",
        "until",
        "if",
        "!",
        "command",
        "exec",
        "builtin",
    }
)
_WRAPPER_VALUE_OPTS: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "timeout": frozenset({"-k", "--kill-after", "-s", "--signal"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "sudo": frozenset(
        {
            "-u",
            "--user",
            "-g",
            "--group",
            "-h",
            "--host",
            "-p",
            "--prompt",
            "-C",
            "--close-from",
            "-T",
            "--command-timeout",
            "-r",
            "--role",
            "-t",
            "--type",
        }
    ),
    "ionice": frozenset({"-c", "-n", "-p"}),
    "stdbuf": frozenset({"-i", "--input", "-o", "--output", "-e", "--error"}),
    "wsl": frozenset({"-d", "--distribution", "-u", "--user", "--cd"}),
    "wsl.exe": frozenset({"-d", "--distribution", "-u", "--user", "--cd"}),
}
_WRAPPER_CMDS = frozenset(
    {
        "env",
        "sudo",
        "time",
        "nohup",
        "nice",
        "ionice",
        "stdbuf",
        "timeout",
        "wsl",
        "wsl.exe",
    }
)
_SHELL_EXEC_CMDS = frozenset({"bash", "sh", "zsh", "dash"})
_SHELL_VALUE_OPTS = frozenset({"-o", "+o", "-O", "+O", "--rcfile", "--init-file"})
_NON_TABLE_SMI_FLAGS = frozenset(
    {"-L", "--list-gpus", "-V", "--version", "-h", "--help", "-q", "--query"}
)
_GPU_ID_COLS = ("index", "gpu_uuid", "uuid", "gpu_bus_id", "pci.bus_id")
NON_PCT_GPU_COLS = frozenset(
    {
        "name",
        "gpu_name",
        "uuid",
        "gpu_uuid",
        "serial",
        "gpu_serial",
        "pci.bus_id",
        "gpu_bus_id",
        "timestamp",
        "driver_version",
        "vbios_version",
        "pstate",
        "display_active",
        "display_mode",
        "persistence_mode",
    }
)


@dataclasses.dataclass(frozen=True)
class GpuQuerySpec:
    cols_idx: tuple[int, int, int]
    gpu_col_idx: int | None
    allow_nounits: bool
    is_polled: bool
    poll_ms: float | None = None
    ts_col_idx: int | None = None
    gpu_col_kind: str | None = None
    n_cols: int | None = None
    first_col_no_colon: bool = False
    first_col_is_pci: bool = False
    require_header: bool = False


@dataclasses.dataclass(frozen=True)
class OtherGpuSpec:
    cols: tuple[str, ...]
    allow_nounits: bool


@dataclasses.dataclass(frozen=True)
class ComputeAppSpec:
    cols: tuple[str, ...]
    allow_nounits: bool


@dataclasses.dataclass(frozen=True)
class ParsedSchema:
    allowed: bool
    gpu_specs: tuple[GpuQuerySpec, ...]
    other_gpu_specs: tuple[OtherGpuSpec, ...]
    is_polled: bool
    poll_ms: float | None
    queried_compute_apps: bool
    compute_app_specs: tuple[ComputeAppSpec, ...]
    unsafe_header_widths: frozenset[int] = frozenset()


def cols_from_list(cols: list[str]) -> tuple[tuple[int, int, int], int | None]:
    """Return ``((i_util, i_used, i_total), gpu_col_idx)`` for validated column names."""
    idx = (
        cols.index("utilization.gpu"),
        cols.index("memory.used"),
        cols.index("memory.total"),
    )
    gpu_col = next((cols.index(c) for c in _GPU_ID_COLS if c in cols), None)
    return idx, gpu_col


def gpu_col_kind_from_list(cols: list[str], gpu_col: int | None) -> str | None:
    """Classify the GPU identifier column as ``index``, ``uuid``, ``pci``, or ``None``."""
    if gpu_col is None:
        return None
    name = cols[gpu_col]
    if name == "index":
        return "index"
    if name in ("gpu_uuid", "uuid"):
        return "uuid"
    return "pci"


def _is_duration_tok(tok: str) -> bool:
    return tok[:1].isdigit() or (tok.startswith(".") and tok[1:2].isdigit())


def _extract_shell_c_payload(tokens: list[str], start_idx: int) -> str | None:
    """Return payload string for ``bash/sh`` ``-c`` (including ``-eo pipefail -c``, ``-oc pipefail``, ``-c --``)."""
    j = start_idx
    saw_c = False
    while j < len(tokens):
        tok = tokens[j]
        if tok in ("--", "-"):
            j += 1
            break
        if tok in _SHELL_VALUE_OPTS:
            j += 2
            continue
        if tok.startswith("--"):
            j += 1
            continue
        if tok.startswith("-"):
            flags = tok[1:]
            if "c" in flags:
                saw_c = True
            j += 1 + flags.count("o") + flags.count("O")
            continue
        if tok.startswith("+") and tok != "+":
            flags = tok[1:]
            j += 1 + flags.count("o") + flags.count("O")
            continue
        break
    return tokens[j] if (saw_c and j < len(tokens)) else None


_SIMPLE_CMD_SUB_RE = re.compile(r"\$\(([^()$]+)\)|`([^`]+)`")


def _extract_nvidia_smi_segments(
    command_hint: str, *, loop_depth: int = 0
) -> list[tuple[list[str], bool]]:
    """Return ``(smi_argv_tokens, in_loop)`` pairs for segments invoking ``nvidia-smi``."""
    out: list[tuple[list[str], bool]] = []
    cur_depth = loop_depth
    for seg in split_shell_segments(command_hint):
        try:
            tokens = shlex.split(seg, posix=True)
        except ValueError:
            tokens = seg.split()
        while tokens and tokens[0] == "done":
            cur_depth = max(0, cur_depth - 1)
            tokens = tokens[1:]

        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if not tok or _ENV_ASSIGN_RE.match(tok):
                i += 1
                continue
            if tok == "do":
                cur_depth += 1
                i += 1
                continue
            low = pathlib.PurePosixPath(tok.replace("\\", "/")).name.lower()
            if low in _SHELL_PREFIX_KEYWORDS:
                i += 1
                if low == "command":
                    abort_cmd = False
                    while i < len(tokens) and tokens[i].startswith("-"):
                        if tokens[i] == "--":
                            i += 1
                            break
                        if "v" in tokens[i] or "V" in tokens[i]:
                            abort_cmd = True
                            break
                        i += 1
                    if abort_cmd:
                        break
                elif low == "exec":
                    while i < len(tokens) and tokens[i].startswith("-"):
                        if tokens[i] == "--":
                            i += 1
                            break
                        i += 2 if tokens[i] == "-a" else 1
                continue
            if low in _WRAPPER_CMDS:
                val_opts = _WRAPPER_VALUE_OPTS.get(low, frozenset())
                i += 1
                while i < len(tokens):
                    cur = tokens[i]
                    if not cur:
                        i += 1
                        continue
                    if cur == "--":
                        i += 1
                        if (
                            low == "timeout"
                            and i < len(tokens)
                            and _is_duration_tok(tokens[i])
                        ):
                            i += 1
                        break
                    if cur in ("-e", "--exec") and low in ("wsl", "wsl.exe"):
                        i += 1
                        break
                    if cur in val_opts:
                        i += 2
                        continue
                    if cur.startswith("-") or _ENV_ASSIGN_RE.match(cur):
                        i += 1
                        continue
                    if low == "timeout" and _is_duration_tok(cur):
                        i += 1
                        break
                    break
                continue
            if low in _SHELL_EXEC_CMDS:
                payload = _extract_shell_c_payload(tokens, i + 1)
                if payload:
                    out.extend(
                        _extract_nvidia_smi_segments(payload, loop_depth=cur_depth)
                    )
                break
            if low in ("nvidia-smi", "nvidia-smi.exe"):
                out.append((tokens[i:], cur_depth > 0))
            break
        for m_sub in _SIMPLE_CMD_SUB_RE.finditer(seg):
            sub_body = m_sub.group(1) or m_sub.group(2)
            if sub_body and "nvidia-smi" in sub_body.lower():
                out.extend(_extract_nvidia_smi_segments(sub_body, loop_depth=cur_depth))
    return out


def _try_parse_poll_flag(argv: list[str], idx: int) -> tuple[bool, float | None, int]:
    """Parse ``-l``/``--loop``/``-lms``/``--loop-ms``; returns ``(matched, poll_ms, new_idx)``."""
    tok = argv[idx]
    for prefix, scale in (
        ("-lms", 1.0),
        ("--loop-ms", 1.0),
        ("--loop", 1000.0),
        ("-l", 1000.0),
    ):
        if tok == prefix:
            if idx + 1 < len(argv) and argv[idx + 1].replace(".", "", 1).isdigit():
                return True, float(argv[idx + 1]) * scale, idx + 1
            return True, None, idx
        if tok.startswith(prefix + "="):
            val = tok.split("=", 1)[1]
            ms = float(val) * scale if val.replace(".", "", 1).isdigit() else None
            return True, ms, idx
        if (
            prefix in ("-l", "-lms")
            and tok.startswith(prefix)
            and tok[len(prefix) :].isdigit()
        ):
            return True, float(tok[len(prefix) :]) * scale, idx
    return False, None, idx


def _parse_smi_argv(
    argv: list[str],
) -> tuple[list[str] | None, list[str] | None, bool, bool, bool, float | None, bool]:
    """Parse flags directly from ``nvidia-smi`` argv tokens."""
    gpu_cols: list[str] | None = None
    app_cols: list[str] | None = None
    allow_nounits = False
    has_noheader = False
    has_poll = False
    poll_ms: float | None = None
    is_non_table = False

    i = 1
    while i < len(argv):
        tok = argv[i]
        low = tok.lower()
        if low.startswith("--query-gpu="):
            gpu_cols = [
                c.strip().lower() for c in tok.split("=", 1)[1].split(",") if c.strip()
            ]
        elif low == "--query-gpu" and i + 1 < len(argv):
            i += 1
            gpu_cols = [c.strip().lower() for c in argv[i].split(",") if c.strip()]
        elif low.startswith("--query-compute-apps="):
            app_cols = [
                c.strip().lower() for c in tok.split("=", 1)[1].split(",") if c.strip()
            ]
        elif low == "--query-compute-apps":
            if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                i += 1
                app_cols = [c.strip().lower() for c in argv[i].split(",") if c.strip()]
            else:
                app_cols = []
        elif low.startswith("--format=") or (low == "--format" and i + 1 < len(argv)):
            raw_fmt = tok.split("=", 1)[1] if "=" in tok else argv[i + 1]
            if "=" not in tok:
                i += 1
            fmt_parts = [p.strip().lower() for p in raw_fmt.split(",")]
            if "nounits" in fmt_parts:
                allow_nounits = True
            if "noheader" in fmt_parts:
                has_noheader = True
        elif tok in _NON_TABLE_SMI_FLAGS or low.startswith("--help-query"):
            is_non_table = True
        else:
            matched_poll, ms, i = _try_parse_poll_flag(argv, i)
            if matched_poll:
                has_poll = True
                if ms is not None:
                    poll_ms = ms
        i += 1
    return (
        gpu_cols,
        app_cols,
        allow_nounits,
        has_noheader,
        has_poll,
        poll_ms,
        is_non_table,
    )


def _is_nounits_numeric_col(col: str, *, allow_nounits: bool) -> bool:
    if col in NON_PCT_GPU_COLS:
        return False
    if allow_nounits:
        return True
    return not (
        col.startswith(("power.", "clocks.", "voltage.")) or "power.limit" in col
    )


def parse_command_schema(command_hint: str) -> ParsedSchema:
    """Parse shell ``command_hint`` into structured ``nvidia-smi`` query schemas."""
    hint = command_hint.strip()
    if not hint:
        return ParsedSchema(True, (), (), False, None, False, ())

    smi_segs = _extract_nvidia_smi_segments(hint)
    if not smi_segs:
        return ParsedSchema(False, (), (), False, None, False, ())

    queried_compute_apps = False
    compute_app_specs: list[ComputeAppSpec] = []
    raw_gpu_specs: list[GpuQuerySpec] = []
    other_gpu_specs: list[OtherGpuSpec] = []
    ambig_headed_lens: set[int] = set()
    ambig_noheader_lens: set[int] = set()
    nounits_headed_lens: set[int] = set()
    nounits_noheader_lens: set[int] = set()
    has_bare_table_seg = False
    bare_polled = False
    bare_poll_ms: float | None = None

    for argv, in_loop in smi_segs:
        (
            gpu_cols,
            app_cols,
            allow_nounits,
            has_noheader,
            has_poll,
            poll_ms,
            is_non_table,
        ) = _parse_smi_argv(argv)
        if app_cols is not None:
            queried_compute_apps = True
            compute_app_specs.append(
                ComputeAppSpec(cols=tuple(app_cols), allow_nounits=allow_nounits)
            )
            continue
        if gpu_cols is None:
            if not is_non_table:
                has_bare_table_seg = True
                if in_loop or has_poll:
                    bare_polled = True
                if poll_ms is not None:
                    bare_poll_ms = poll_ms
            continue

        if {"utilization.gpu", "memory.used", "memory.total"}.issubset(gpu_cols):
            cols_idx, gpu_col = cols_from_list(gpu_cols)
            ts_col = gpu_cols.index("timestamp") if "timestamp" in gpu_cols else None
            raw_gpu_specs.append(
                GpuQuerySpec(
                    cols_idx=cols_idx,
                    gpu_col_idx=gpu_col,
                    allow_nounits=allow_nounits,
                    is_polled=bool(in_loop or has_poll),
                    poll_ms=poll_ms,
                    ts_col_idx=ts_col,
                    gpu_col_kind=gpu_col_kind_from_list(gpu_cols, gpu_col),
                    n_cols=len(gpu_cols),
                    first_col_no_colon=gpu_cols[0]
                    not in ("timestamp", "pci.bus_id", "gpu_bus_id"),
                    first_col_is_pci=gpu_cols[0] in ("pci.bus_id", "gpu_bus_id")
                    and gpu_col != 0,
                )
            )
            continue

        n_cols = len(gpu_cols)
        has_two_mem = sum(1 for c in gpu_cols if c.startswith("memory.")) >= 2
        is_pct_mem_ambig = {"utilization.gpu", "memory.free", "memory.total"}.issubset(
            gpu_cols
        ) or (
            n_cols >= 3
            and has_two_mem
            and any(c.startswith("utilization.") or c == "fan.speed" for c in gpu_cols)
        )
        if is_pct_mem_ambig:
            (ambig_noheader_lens if has_noheader else ambig_headed_lens).add(n_cols)
        elif (
            sum(
                1
                for c in gpu_cols
                if _is_nounits_numeric_col(c, allow_nounits=allow_nounits)
            )
            >= 3
        ):
            (nounits_noheader_lens if has_noheader else nounits_headed_lens).add(n_cols)
        other_gpu_specs.append(
            OtherGpuSpec(cols=tuple(gpu_cols), allow_nounits=allow_nounits)
        )

    if raw_gpu_specs:
        safe_gpu_specs: list[GpuQuerySpec] = []
        unsafe_widths: set[int] = set()
        for s in raw_gpu_specs:
            width = s.n_cols or 0
            if width in ambig_noheader_lens or (
                s.allow_nounits and width in nounits_noheader_lens
            ):
                unsafe_widths.add(width)
                continue
            req_hdr = width in ambig_headed_lens or (
                s.allow_nounits and width in nounits_headed_lens
            )
            safe_gpu_specs.append(dataclasses.replace(s, require_header=req_hdr))
        if safe_gpu_specs:
            unsafe_widths -= {s.n_cols for s in safe_gpu_specs if s.n_cols is not None}
            poll_vals = [s.poll_ms for s in safe_gpu_specs if s.poll_ms is not None]
            return ParsedSchema(
                allowed=True,
                gpu_specs=tuple(safe_gpu_specs),
                other_gpu_specs=tuple(other_gpu_specs),
                is_polled=any(s.is_polled for s in safe_gpu_specs),
                poll_ms=min(poll_vals) if poll_vals else None,
                queried_compute_apps=queried_compute_apps,
                compute_app_specs=tuple(compute_app_specs),
                unsafe_header_widths=frozenset(unsafe_widths),
            )
        return ParsedSchema(
            False,
            (),
            tuple(other_gpu_specs),
            False,
            None,
            queried_compute_apps,
            tuple(compute_app_specs),
            frozenset(unsafe_widths),
        )
    if ambig_headed_lens or ambig_noheader_lens:
        return ParsedSchema(
            False,
            (),
            tuple(other_gpu_specs),
            False,
            None,
            queried_compute_apps,
            tuple(compute_app_specs),
        )
    if has_bare_table_seg:
        return ParsedSchema(
            True,
            (),
            tuple(other_gpu_specs),
            bare_polled,
            bare_poll_ms,
            queried_compute_apps,
            tuple(compute_app_specs),
        )
    return ParsedSchema(
        False,
        (),
        tuple(other_gpu_specs),
        False,
        None,
        queried_compute_apps,
        tuple(compute_app_specs),
    )
