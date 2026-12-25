"""Stdlib-only nvidia-smi CSV parser for live LOW_GPU_UTIL anomaly detection."""

from __future__ import annotations

import dataclasses
import datetime as _dt
import re

from tools.agent.rsi_nvidia_smi_cmd import (
    ComputeAppSpec,
    GpuQuerySpec,
    OtherGpuSpec,
    ParsedSchema,
    cols_from_list,
    gpu_col_kind_from_list,
    parse_command_schema,
)

LOW_GPU_UTIL_THRESHOLD_PCT = 75
NVIDIA_SMI_ACTIVE_VRAM_MIN_MIB = 1024
NVIDIA_SMI_ACTIVE_VRAM_MIN_RATIO = 0.15
NVIDIA_SMI_ACTIVE_UTIL_MIN_PCT = 30.0
NVIDIA_SMI_FREE_HEADROOM_MAX_USED_RATIO = 0.70
_HEADROOM_EPS = 1e-9
_MULTI_GPU_TICK_WINDOW_SEC = 0.15

NVIDIA_SMI_CSV_UTIL_RE = re.compile(
    r"^(?:GPU\s*\d+\s*:\s*)?"
    r"(?:\d{4}[/-]\d{2}[/-]\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?\s*,\s*)?"
    r"(?:GPU\s*\d+\s*:\s*)?"
    r"(\d{1,3}(?:\.\d+)?)\s*%,\s*"
    r"(\d+(?:\.\d+)?)\s*(MiB|GiB),\s*"
    r"(\d+(?:\.\d+)?)\s*(MiB|GiB)[ \t]*$",
    re.MULTILINE,
)

_GPU_PREFIX_RE = re.compile(r"^(GPU\s*\d+)\s*:\s*", re.IGNORECASE)
_GPU_TAG_ANY_RE = re.compile(r"\b(GPU\s*\d+)\s*:", re.IGNORECASE)
_COMPUTE_APP_TABLE_RE = re.compile(
    r"^\|\s*\d+\s+(?:(?:\d+|N/A)\s+){0,3}\d+\s+C(?:\+G)?\s+\S+",
    re.MULTILINE | re.IGNORECASE,
)
_HEADER_CELL_RE = re.compile(r"^[a-z][a-z0-9_.]*(?:\s*\[[^\]]+\])?$")
_KNOWN_SMI_SINGLE_WORD_COLS = frozenset(
    {"index", "timestamp", "name", "uuid", "serial", "count", "pstate", "fan"}
)
_GPU_HEADER_DOTTED_PREFIXES = (
    "utilization.",
    "memory.",
    "temperature.",
    "clocks.",
    "power.",
    "fan.",
    "pci.",
    "pcie.",
    "ecc.",
    "encoder.",
    "decoder.",
    "accounting.",
    "driver_model.",
    "inforom.",
    "mig.",
)
_PCT_CELL_RE = re.compile(r"^\s*(\d{1,3}(?:\.\d+)?)\s*(%)?\s*$")
_MEM_CELL_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(MiB|GiB)?\s*$")
_PURE_NUM_OR_UNIT_RE = re.compile(
    r"^\s*\d+(?:\.\d+)?\s*(?:%|MiB|GiB|W|C|MHz)?\s*$", re.IGNORECASE
)
_GPU_HARDWARE_NAME_RE = re.compile(
    r"^(?:NVIDIA\b|Tesla\b|Quadro\b|GeForce\b|(?:GPU|MIG)-[0-9a-fA-F-]+)",
    re.IGNORECASE,
)
_PCI_BUS_ID_RE = re.compile(
    r"^[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]$"
)
_TS_CELL_RE = re.compile(
    r"^\s*(\d{4}[/-]\d{2}[/-]\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)"
)
_TS_ANY_RE = re.compile(r"\b(\d{4}[/-]\d{2}[/-]\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)")


@dataclasses.dataclass(frozen=True)
class _Sample:
    util: float
    used_mib: float
    total_mib: float
    ts: str | None
    gpu_key: str | None


def _to_mib(val: float, unit: str | None) -> float:
    return val * 1024.0 if unit == "GiB" else val


_GPU_ONLY_HEADER_COLS = frozenset(
    {
        "index",
        "pstate",
        "driver_version",
        "vbios_version",
        "kmd_version",
        "display_active",
        "display_mode",
        "display_attached",
        "persistence_mode",
        "compute_mode",
        "serial",
        "uuid",
        "count",
    }
)
_APP_ONLY_HEADER_COLS = frozenset(
    {"pid", "process_name", "used_gpu_memory", "used_memory"}
)


def _is_known_header_col(col: str) -> bool:
    return "." in col or "_" in col or col in _KNOWN_SMI_SINGLE_WORD_COLS


def _parse_header_line(
    line: str, *, is_polled: bool = False
) -> tuple[str, GpuQuerySpec | None, tuple[str, ...] | None]:
    """Inspect one line for a strict CSV header; returns ``(kind, header_spec, cols)``."""
    if not line or line.startswith((" ", "\t")):
        return "none", None, None
    body = _GPU_PREFIX_RE.sub("", line.rstrip())
    low = body.lower()
    if "--" in low or "=" in low:
        return "none", None, None
    raw_cells = [c.strip() for c in low.split(",")]
    if len(raw_cells) < 2 or not all(_HEADER_CELL_RE.match(c) for c in raw_cells):
        return "none", None, None
    parts = [c.split("[", 1)[0].strip() for c in raw_cells]
    if (
        not all(_is_known_header_col(p) for p in parts)
        or any(p in _APP_ONLY_HEADER_COLS for p in parts)
        or not any(
            p.startswith(_GPU_HEADER_DOTTED_PREFIXES) or p in _GPU_ONLY_HEADER_COLS
            for p in parts
        )
    ):
        return "none", None, None
    if {"utilization.gpu", "memory.used", "memory.total"}.issubset(parts):
        idx, gpu_col = cols_from_list(parts)
        ts_col = parts.index("timestamp") if "timestamp" in parts else None
        spec = GpuQuerySpec(
            idx,
            gpu_col,
            allow_nounits=True,
            is_polled=is_polled,
            ts_col_idx=ts_col,
            gpu_col_kind=gpu_col_kind_from_list(parts, gpu_col),
            n_cols=len(parts),
            first_col_no_colon=parts[0]
            not in ("timestamp", "pci.bus_id", "gpu_bus_id"),
            first_col_is_pci=parts[0] in ("pci.bus_id", "gpu_bus_id") and gpu_col != 0,
        )
        return "used", spec, None
    has_two_mem = sum(1 for c in parts if c.startswith("memory.")) >= 2
    cols_t = tuple(parts)
    if not (
        has_two_mem
        and any(c.startswith("utilization.") or c == "fan.speed" for c in parts)
    ):
        return "clear", None, cols_t
    if "memory.free" in parts:
        return "free", None, cols_t
    return "other", None, cols_t


_PSTATE_CELL_RE = re.compile(r"^P\d{1,2}$", re.IGNORECASE)
_VERSION_CELL_RE = re.compile(r"^\d+(?:\.[0-9A-Fa-f]+)+$")
_TEMP_CELL_RE = re.compile(r"^\d+(?:\.\d+)?$")
_CLOCK_CELL_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(MHz)?\s*$", re.IGNORECASE)
_POWER_CELL_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(W)?\s*$", re.IGNORECASE)
_SERIAL_CELL_RE = re.compile(r"^(?:\d{4,}|(?=[A-Z0-9_-]*\d)[A-Z0-9_-]{6,})$")
_GPU_STATUS_COLS = frozenset(
    {
        "display_active",
        "display_mode",
        "display_attached",
        "persistence_mode",
        "compute_mode",
    }
)
_GPU_STATUS_VALUES = frozenset(
    {
        "enabled",
        "disabled",
        "default",
        "exclusive_thread",
        "exclusive_process",
        "prohibited",
    }
)
_NA_CELLS = frozenset({"n/a", "[n/a]", "[not supported]"})
_NON_PROC_SENTINELS = _NA_CELLS | frozenset(
    {"[requested functionality has been deprecated]"}
)


def _is_valid_proc_name(cell: str) -> bool:
    s = cell.strip()
    if (
        not s
        or "%" in s
        or s.lower() in _NON_PROC_SENTINELS
        or _PURE_NUM_OR_UNIT_RE.match(s)
        or _GPU_HARDWARE_NAME_RE.match(s)
        or _PCI_BUS_ID_RE.match(s)
    ):
        return False
    return bool(re.search(r"[A-Za-z_/.\\-]", s))


def _is_positive_pid(cell: str) -> bool:
    s = cell.strip()
    return s.isdigit() and int(s) > 0


def _cell_matches_gpu_col(col: str, cell: str, *, allow_nounits: bool) -> bool:
    low = cell.lower()
    if low in _NON_PROC_SENTINELS:
        return True
    if col in ("index", "count") or col.startswith("pcie.link."):
        return cell.isdigit() and int(cell) <= 64
    if col.startswith("temperature."):
        return bool(_TEMP_CELL_RE.match(cell)) and float(cell) <= 150.0
    if col in ("gpu_uuid", "uuid"):
        return cell.upper().startswith(("GPU-", "MIG-"))
    if col.startswith("memory."):
        m_mem = _MEM_CELL_RE.match(cell)
        return bool(m_mem and (allow_nounits or m_mem.group(2)))
    if col.startswith("utilization.") or col == "fan.speed":
        m_pct = _PCT_CELL_RE.match(cell)
        return bool(
            m_pct
            and (allow_nounits or m_pct.group(2))
            and 0.0 <= float(m_pct.group(1)) <= 100.0
        )
    if col.startswith("clocks."):
        m_clk = _CLOCK_CELL_RE.match(cell)
        return bool(
            m_clk
            and (m_clk.group(2) or (allow_nounits and float(m_clk.group(1)) <= 5000.0))
        )
    if col.startswith("power.") or "power.limit" in col:
        m_pwr = _POWER_CELL_RE.match(cell)
        return bool(
            m_pwr
            and (m_pwr.group(2) or (allow_nounits and float(m_pwr.group(1)) <= 2000.0))
        )
    if col == "pstate":
        return bool(_PSTATE_CELL_RE.match(cell))
    if col in ("driver_version", "vbios_version", "kmd_version"):
        return bool(_VERSION_CELL_RE.match(cell))
    if col in _GPU_STATUS_COLS:
        return low in _GPU_STATUS_VALUES
    if col in ("name", "gpu_name"):
        return bool(_GPU_HARDWARE_NAME_RE.match(cell))
    if col in ("pci.bus_id", "gpu_bus_id"):
        return bool(_PCI_BUS_ID_RE.match(cell))
    if col == "timestamp":
        return bool(_TS_CELL_RE.match(cell))
    if col in ("serial", "gpu_serial"):
        return bool(_SERIAL_CELL_RE.match(cell))
    return False


def _matches_other_gpu_query(
    parts: list[str], other_specs: tuple[OtherGpuSpec, ...]
) -> bool:
    """Return True when ``parts`` matches a declared non-used ``--query-gpu`` row."""
    for spec in other_specs:
        if len(parts) == len(spec.cols) and all(
            _cell_matches_gpu_col(col, cell, allow_nounits=spec.allow_nounits)
            for col, cell in zip(spec.cols, parts, strict=True)
        ):
            return True
    return False


_VALID_APP_COLS = frozenset(
    {
        "pid",
        "process_name",
        "name",
        "gpu_uuid",
        "gpu_bus_id",
        "gpu_name",
        "gpu_serial",
        "timestamp",
    }
)


def _detect_compute_app(
    norm: str,
    specs: tuple[ComputeAppSpec, ...],
    other_gpu_specs: tuple[OtherGpuSpec, ...],
    *,
    exclude_line_indices: set[int],
) -> bool:
    """Detect whether output reports at least one active GPU compute process."""
    if _COMPUTE_APP_TABLE_RE.search(norm):
        return True
    for lineno, line in enumerate(norm.splitlines()):
        if lineno in exclude_line_indices:
            continue
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if other_gpu_specs and _matches_other_gpu_query(parts, other_gpu_specs):
            continue
        for spec in specs:
            cols = spec.cols
            if not cols or len(parts) != len(cols):
                continue
            if "pid" in cols and not _is_positive_pid(parts[cols.index("pid")]):
                continue
            if any(
                c in cols and not _is_valid_proc_name(parts[cols.index(c)])
                for c in ("process_name", "name")
            ):
                continue
            if "gpu_uuid" in cols and not parts[
                cols.index("gpu_uuid")
            ].upper().startswith(("GPU-", "MIG-")):
                continue
            if "gpu_bus_id" in cols and not _PCI_BUS_ID_RE.match(
                parts[cols.index("gpu_bus_id")]
            ):
                continue
            if "gpu_name" in cols and not _GPU_HARDWARE_NAME_RE.match(
                parts[cols.index("gpu_name")]
            ):
                continue
            if "gpu_serial" in cols:
                gser = parts[cols.index("gpu_serial")]
                if gser.lower() not in _NA_CELLS and not _SERIAL_CELL_RE.match(gser):
                    continue
            if "timestamp" in cols and not _TS_CELL_RE.match(
                parts[cols.index("timestamp")]
            ):
                continue
            mem_idx = next(
                (
                    cols.index(c)
                    for c in ("used_gpu_memory", "used_memory")
                    if c in cols
                ),
                None,
            )
            if mem_idx is not None:
                mc = parts[mem_idx]
                if mc.lower() in _NA_CELLS:
                    return True
                m_m = _MEM_CELL_RE.match(mc)
                if m_m and (spec.allow_nounits or m_m.group(2)):
                    return True
                continue
            if "pid" in cols and set(cols) <= _VALID_APP_COLS:
                return True

        if not any(s.cols for s in specs) and len(parts) in (3, 4):
            last = parts[-1]
            has_mem = last.lower() in _NA_CELLS or bool(
                (m_last := _MEM_CELL_RE.match(last)) and m_last.group(2)
            )
            if (
                has_mem
                and _is_positive_pid(parts[0])
                and _is_valid_proc_name(parts[-2])
            ):
                return True
    return False


def _parse_schema_row(
    line: str,
    cols_idx: tuple[int, int, int],
    gpu_col_idx: int | None,
    *,
    allow_nounits: bool,
    ts_col_idx: int | None = None,
    gpu_col_kind: str | None = None,
    n_cols: int | None = None,
    first_col_no_colon: bool = False,
    first_col_is_pci: bool = False,
) -> _Sample | None:
    if not line or line.startswith((" ", "\t")):
        return None
    gpu_key: str | None = None
    body = line
    m_pref = _GPU_PREFIX_RE.match(body)
    if m_pref is not None:
        gpu_key = m_pref.group(1).upper()
        body = body[m_pref.end() :]
    parts = body.split(",")
    i_util, i_used, i_total = cols_idx
    need_cols = max(i_util, i_used, i_total, gpu_col_idx or 0, ts_col_idx or 0) + 1
    if (n_cols is not None and len(parts) != n_cols) or len(parts) < need_cols:
        return None
    if first_col_no_colon and ":" in parts[0]:
        return None
    if first_col_is_pci and not _PCI_BUS_ID_RE.match(parts[0].strip()):
        return None
    if gpu_col_idx is not None:
        g_cell = parts[gpu_col_idx].strip()
        if gpu_col_kind == "index" and not g_cell.isdigit():
            return None
        if gpu_col_kind == "uuid" and not g_cell.upper().startswith(("GPU-", "MIG-")):
            return None
        if gpu_col_kind == "pci" and not _PCI_BUS_ID_RE.match(g_cell):
            return None
        gpu_key = g_cell
    ts: str | None = None
    if ts_col_idx is not None:
        m_ts_req = _TS_CELL_RE.match(parts[ts_col_idx])
        if m_ts_req is None:
            return None
        ts = m_ts_req.group(1)
    else:
        m_ts = _TS_CELL_RE.match(parts[0])
        ts = m_ts.group(1) if m_ts is not None else None
    util_cell = parts[i_util].strip()
    m_u_pref = _GPU_PREFIX_RE.match(util_cell)
    if m_u_pref is not None:
        if gpu_key is None:
            gpu_key = m_u_pref.group(1).upper()
        util_cell = util_cell[m_u_pref.end() :]
    m_u = _PCT_CELL_RE.match(util_cell)
    m_used = _MEM_CELL_RE.match(parts[i_used])
    m_tot = _MEM_CELL_RE.match(parts[i_total])
    if not (m_u and m_used and m_tot):
        return None
    if not allow_nounits and not (m_u.group(2) and m_used.group(2) and m_tot.group(2)):
        return None
    util = float(m_u.group(1))
    used_mib = _to_mib(float(m_used.group(1)), m_used.group(2))
    total_mib = _to_mib(float(m_tot.group(1)), m_tot.group(2))
    if not (0.0 <= util <= 100.0 and total_mib > 0.0):
        return None
    return _Sample(util, used_mib, total_mib, ts, gpu_key)


def _spec_sig(
    spec: GpuQuerySpec,
) -> tuple[int | None, tuple[int, int, int], int | None, int | None]:
    return (spec.n_cols, spec.cols_idx, spec.gpu_col_idx, spec.ts_col_idx)


def _extract_samples(
    norm: str, schema: ParsedSchema
) -> tuple[list[_Sample], set[int], tuple[OtherGpuSpec, ...]]:
    """Parse nvidia-smi CSV rows and return ``(samples, matched_lines, header_other_specs)``."""
    samples: list[_Sample] = []
    matched_lines: set[int] = set()
    header_other_specs: list[OtherGpuSpec] = []
    header_mode = "none"
    header_spec: GpuQuerySpec | None = None
    skip_header_ncols: int | None = None

    for lineno, line in enumerate(norm.splitlines()):
        h_kind, h_spec, h_other_cols = _parse_header_line(
            line, is_polled=schema.is_polled
        )
        if h_other_cols is not None:
            header_other_specs.append(OtherGpuSpec(h_other_cols, allow_nounits=True))
        if h_kind == "used" and h_spec is not None:
            if h_spec.n_cols in schema.unsafe_header_widths:
                header_mode = "other"
                header_spec = None
                skip_header_ncols = len(line.split(","))
            else:
                if schema.gpu_specs:
                    h_sig = _spec_sig(h_spec)
                    matching = [s for s in schema.gpu_specs if _spec_sig(s) == h_sig]
                    eff_nounits = any(s.allow_nounits for s in matching)
                    h_spec = dataclasses.replace(h_spec, allow_nounits=eff_nounits)
                header_mode = "used"
                header_spec = h_spec
                skip_header_ncols = None
            matched_lines.add(lineno)
            continue
        if h_kind == "clear":
            header_mode = "none"
            header_spec = None
            skip_header_ncols = None
            matched_lines.add(lineno)
            continue
        if h_kind in ("free", "other"):
            header_mode = h_kind
            header_spec = None
            skip_header_ncols = len(line.split(","))
            matched_lines.add(lineno)
            continue
        if header_mode in ("free", "other"):
            if not line.strip() or len(line.split(",")) == skip_header_ncols:
                continue
            header_mode = "none"
            skip_header_ncols = None

        if schema.gpu_specs or header_spec is not None:
            if header_spec is not None:
                h_sig = _spec_sig(header_spec)
                active_specs: tuple[GpuQuerySpec, ...] = (header_spec,) + tuple(
                    s
                    for s in schema.gpu_specs
                    if not s.require_header and _spec_sig(s) != h_sig
                )
            else:
                active_specs = tuple(
                    s for s in schema.gpu_specs if not s.require_header
                )
            for spec in active_specs:
                row = _parse_schema_row(
                    line,
                    spec.cols_idx,
                    spec.gpu_col_idx,
                    allow_nounits=spec.allow_nounits,
                    ts_col_idx=spec.ts_col_idx,
                    gpu_col_kind=spec.gpu_col_kind,
                    n_cols=spec.n_cols,
                    first_col_no_colon=spec.first_col_no_colon,
                    first_col_is_pci=spec.first_col_is_pci,
                )
                if row is not None:
                    samples.append(row)
                    matched_lines.add(lineno)
                    break
        else:
            m = NVIDIA_SMI_CSV_UTIL_RE.match(line)
            if m is None:
                continue
            util = float(m.group(1))
            used_mib = _to_mib(float(m.group(2)), m.group(3))
            total_mib = _to_mib(float(m.group(4)), m.group(5))
            if not (0.0 <= util <= 100.0 and total_mib > 0.0):
                continue
            m_pref = _GPU_TAG_ANY_RE.search(line)
            gpu_key = m_pref.group(1).upper() if m_pref is not None else None
            m_ts = _TS_ANY_RE.search(line)
            ts = m_ts.group(1) if m_ts is not None else None
            samples.append(_Sample(util, used_mib, total_mib, ts, gpu_key))
            matched_lines.add(lineno)

    return samples, matched_lines, tuple(header_other_specs)


def _ts_to_epoch_sec(ts: str) -> float | None:
    norm = ts.replace("/", "-").replace("T", " ").strip()
    try:
        return _dt.datetime.fromisoformat(norm).timestamp()
    except ValueError:
        return None


def _group_samples_by_gpu(
    samples: list[_Sample], *, is_polled: bool, poll_ms: float | None
) -> tuple[list[list[_Sample]], bool]:
    """Partition rows into per-GPU time series; returns ``(groups, is_time_series)``."""
    if any(s.gpu_key is not None for s in samples):
        by_key: dict[str, list[_Sample]] = {}
        for s in samples:
            by_key.setdefault(s.gpu_key or "_default", []).append(s)
        groups = list(by_key.values())
        return groups, is_polled or any(len(g) >= 2 for g in groups)

    if any(s.ts is not None for s in samples):
        allow_tick_split = (
            poll_ms is None or poll_ms > _MULTI_GPU_TICK_WINDOW_SEC * 1000.0
        )
        if allow_tick_split:
            ticks: list[list[_Sample]] = []
            tick_times: list[list[float]] = []
            tick_start: float | None = None
            for s in samples:
                t_sec = _ts_to_epoch_sec(s.ts) if s.ts is not None else None
                if (
                    ticks
                    and t_sec is not None
                    and tick_start is not None
                    and abs(t_sec - tick_start) <= _MULTI_GPU_TICK_WINDOW_SEC
                ):
                    ticks[-1].append(s)
                    tick_times[-1].append(t_sec)
                else:
                    ticks.append([s])
                    tick_times.append([t_sec] if t_sec is not None else [])
                    tick_start = t_sec
            max_per_tick = max((len(tk) for tk in ticks), default=1)
            if max_per_tick > 1:
                intra_gaps = [
                    abs(times[k] - times[k - 1])
                    for times in tick_times
                    for k in range(1, len(times))
                ]
                inter_gaps = [
                    abs(tick_times[t_i][0] - tick_times[t_i - 1][-1])
                    for t_i in range(1, len(tick_times))
                    if tick_times[t_i - 1] and tick_times[t_i]
                ]
                max_intra = max(intra_gaps, default=0.0)
                min_inter = min(inter_gaps, default=1.0)
                if not inter_gaps or min_inter > max(0.05, max_intra * 2.0):
                    slot_groups: list[list[_Sample]] = [[] for _ in range(max_per_tick)]
                    for tk in ticks:
                        for slot_i, s in enumerate(tk):
                            slot_groups[slot_i].append(s)
                    groups = [g for g in slot_groups if g]
                    return groups, is_polled or any(len(g) >= 2 for g in groups)
        return [samples], len(samples) >= 2

    if is_polled:
        for k in range(2, min(17, len(samples) // 2 + 1)):
            if len(samples) % k != 0:
                continue
            slots = [samples[j::k] for j in range(k)]
            if not all(
                (max(s.used_mib for s in sl) - min(s.used_mib for s in sl)) <= 256.0
                and (max(s.total_mib for s in sl) - min(s.total_mib for s in sl)) <= 1.0
                for sl in slots
            ):
                continue
            used_means = [sum(s.used_mib for s in sl) / len(sl) for sl in slots]
            tot_means = [sum(s.total_mib for s in sl) / len(sl) for sl in slots]
            if (max(used_means) - min(used_means) > 512.0) or (
                max(tot_means) - min(tot_means) > 512.0
            ):
                return slots, True
        return [samples], len(samples) >= 2

    return [[s] for s in samples], False


def _is_busy_or_saturated(group: list[_Sample]) -> bool:
    for s in group:
        if s.util >= float(LOW_GPU_UTIL_THRESHOLD_PCT):
            return True
        if (s.used_mib / s.total_mib) > (
            NVIDIA_SMI_FREE_HEADROOM_MAX_USED_RATIO + _HEADROOM_EPS
        ):
            return True
    return False


def _has_active_free_headroom(used_mib: float, total_mib: float) -> bool:
    floor_mib = max(
        float(NVIDIA_SMI_ACTIVE_VRAM_MIN_MIB),
        NVIDIA_SMI_ACTIVE_VRAM_MIN_RATIO * total_mib,
    )
    return used_mib >= floor_mib and (used_mib / total_mib) <= (
        NVIDIA_SMI_FREE_HEADROOM_MAX_USED_RATIO + _HEADROOM_EPS
    )


def has_low_nvidia_smi_util(text: str, *, command_hint: str = "") -> bool:
    """Detect low GPU util with free VRAM headroom from live nvidia-smi CSV rows."""
    schema = parse_command_schema(command_hint)
    if not schema.allowed:
        return False

    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    samples, gpu_lines, header_other_specs = _extract_samples(norm, schema)
    if not samples:
        return False

    has_compute_app = _detect_compute_app(
        norm,
        schema.compute_app_specs,
        schema.other_gpu_specs + header_other_specs,
        exclude_line_indices=gpu_lines,
    )
    if schema.queried_compute_apps and not has_compute_app:
        return False

    groups, time_series = _group_samples_by_gpu(
        samples, is_polled=schema.is_polled, poll_ms=schema.poll_ms
    )
    any_busy_sibling = len(groups) > 1 and any(_is_busy_or_saturated(g) for g in groups)

    for grp in groups:
        allow_compute_boost = has_compute_app and not any_busy_sibling
        if time_series and len(grp) >= 2:
            mean_used = sum(s.used_mib for s in grp) / len(grp)
            mean_tot = sum(s.total_mib for s in grp) / len(grp)
            if not _has_active_free_headroom(mean_used, mean_tot):
                continue
            max_u = max(s.util for s in grp)
            if max_u < NVIDIA_SMI_ACTIVE_UTIL_MIN_PCT and not allow_compute_boost:
                continue
            mean_u = sum(s.util for s in grp) / len(grp)
            if mean_u < float(LOW_GPU_UTIL_THRESHOLD_PCT):
                return True
        else:
            for s in grp:
                if not _has_active_free_headroom(s.used_mib, s.total_mib):
                    continue
                if s.util < float(LOW_GPU_UTIL_THRESHOLD_PCT) and (
                    s.util >= NVIDIA_SMI_ACTIVE_UTIL_MIN_PCT or allow_compute_boost
                ):
                    return True
    return False
