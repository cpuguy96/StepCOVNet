"""StepMania chart parsing for event-based onset detection."""

import pathlib

import numpy as np

from stepcovnet.dataset_prep import training_loader

MAX_STEPS_PER_CHART = 2048

_DIFFICULTY_MAP = {"beginner": 0, "easy": 1, "medium": 2, "hard": 3, "challenge": 4}


def _is_chart_json(chart_path: str | pathlib.Path) -> bool:
    return pathlib.Path(chart_path).suffix.lower() == ".json"


def parse_step_chart(
    chart_path: str | pathlib.Path,
    binary_timings: bool = False,
    *,
    chart_index: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse step times and arrow codes from a StepMania chart file.

    Args:
        chart_path: Path to a ``.chart.json`` or legacy text StepMania chart.
        binary_timings: If True, return zeroed arrow column codes instead of
            decoding base-4 arrow strings.
        chart_index: Block index when ``chart_path`` is ``.chart.json``.

    Returns:
        Tuple ``(times_sec, column_codes)`` of float64 step times and int32
        arrow codes.

    Raises:
        ValueError: If a base-4 arrow token contains characters outside ``0..3``.
    """
    if _is_chart_json(chart_path):
        return (
            training_loader.load_chart_times_sec(chart_path, chart_index),
            training_loader.load_chart_column_codes(
                chart_path,
                chart_index,
                binary_timings=binary_timings,
            ),
        )

    with pathlib.Path(chart_path).open() as f:
        f.readline()  # TITLE
        f.readline()  # BPM
        f.readline()  # NOTES
        difficulty_level = f.readline().strip().lower().split(" ")[1]
        _ = _DIFFICULTY_MAP.get(difficulty_level, 2)
        times: list[float] = []
        cols: list[int] = []
        for line in f:
            if line.startswith("DIFFICULTY"):
                break
            arrows, timing = line.strip().split(" ")
            times.append(float(timing))
            if binary_timings:
                cols.append(0)
            else:
                if not arrows or not set(arrows).issubset({"0", "1", "2", "3"}):
                    raise ValueError(
                        f"Invalid character found in base 4 string: '{arrows}'. Only '0', '1', '2', '3' are allowed."
                    )
                cols.append(int(arrows, 4))
    return np.asarray(times, dtype=np.float64), np.asarray(cols, dtype=np.int32)


def _parse_step_times(chart_path: str, *, chart_index: int = 0) -> np.ndarray:
    """Parse a StepMania chart file and return step times in seconds."""
    times, _cols = parse_step_chart(
        chart_path,
        binary_timings=True,
        chart_index=chart_index,
    )
    return np.sort(times)


def count_steps(chart_path: str, *, chart_index: int = 0) -> int:
    """Return the number of steps in a StepMania chart.

    Args:
        chart_path: Path to the StepMania chart file (.txt, .sm, or .chart.json).
        chart_index: Block index when ``chart_path`` is ``.chart.json``.

    Returns:
        Number of step rows parsed from the chart difficulty section.
    """
    return int(len(_parse_step_times(chart_path, chart_index=chart_index)))


def chart_exceeds_step_cap(
    chart_path: str,
    max_steps: int = MAX_STEPS_PER_CHART,
    *,
    chart_index: int = 0,
) -> bool:
    """Return whether a chart has more steps than the allowed cap.

    Args:
        chart_path: Path to the StepMania chart file (.txt or .chart.json).
        max_steps: Maximum allowed steps per chart.
        chart_index: Block index when ``chart_path`` is ``.chart.json``.

    Returns:
        True when ``count_steps(chart_path)`` is greater than ``max_steps``.
    """
    return count_steps(chart_path, chart_index=chart_index) > max_steps


def load_onset_times(
    chart_path: str,
    *,
    max_steps: int | None = MAX_STEPS_PER_CHART,
    chart_index: int = 0,
) -> np.ndarray | None:
    """Load sorted step onset times in seconds from a StepMania chart.

    Args:
        chart_path: Path to the StepMania chart file (.txt, .sm, or .chart.json).
        max_steps: When set, return ``None`` if the chart has more than this
            many steps. Pass ``None`` to disable the cap check.
        chart_index: Block index when ``chart_path`` is ``.chart.json``.

    Returns:
        Sorted ascending array of step times in seconds, or ``None`` when
        ``max_steps`` is set and the chart exceeds that limit.
    """
    times = _parse_step_times(chart_path, chart_index=chart_index)
    if max_steps is not None and len(times) > max_steps:
        return None
    return times
